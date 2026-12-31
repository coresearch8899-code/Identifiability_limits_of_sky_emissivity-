"""Variance-based (Sobol) sensitivity of the retrieved monthly mean sky emissivity
(Section 2.8). Eq. (2) is linear in eps_sky, so Eq. (1) is inverted in closed form
for each hourly sample; the remaining parameters stay at their posterior means."""
import json
import os

import numpy as np
import pandas as pd
from SALib.analyze import sobol
from SALib.sample import sobol as sobol_sample

from common import CP, LE, LV, RD, RV, SIGMA, WORK, esat
from model import EPS_B

hr = pd.read_pickle(os.path.join(WORK, "hourly.pkl"))
post = dict(np.load(os.path.join(WORK, "posterior_fwd.npz")))
th = {k: float(np.mean(post[k])) for k in ["C", "a_h", "b_h", "n_h", "f_dew"]}

loc_t = hr.index + pd.Timedelta(hours=7)
base = (loc_t >= "2025-09-01") & hr["valid"].values & hr["night"].values & hr["regime"].notna().values
H = hr.loc[base]
month = (H.index + pd.Timedelta(hours=7)).to_period("M")
months = month.unique().sort_values()
tp_all = hr["tp"]
Td_qm = H["Td"].values
Td_raw = np.where(H["sat_frac"] > 0, np.minimum(H["Td_raw"], H["Ta"]), H["Td_st"])
Ta = H["Ta"].values + 273.15
v, p, dTdt, Tm = H["v"].values, H["p"].values, H["dTdt"].values, H["Tm"].values

problem = {"num_vars": 5,
           "names": ["eps_m", "delta_s", "tilt", "dew_sub", "rain_thr"],
           "bounds": [[0.78, 0.92], [-0.3, 0.9], [5.0, 15.0], [0.0, 1.0], [0.05, 0.5]]}
X = sobol_sample.sample(problem, 2 ** 12, calc_second_order=False, seed=42)
print("model evaluations:", len(X))


def rain_mask(thr):
    wet = tp_all > thr
    flag = wet | wet.shift(1, fill_value=False) | wet.shift(2, fill_value=False)
    return ~flag.loc[H.index].values


h_c = th["a_h"] + th["b_h"] * np.clip(v, 1e-3, None) ** th["n_h"]
rho_a = p * 100 / (RD * Ta)
h_m = h_c / (rho_a * CP * LE ** (2 / 3))
codes = pd.Categorical(month, categories=months).codes
Y = np.empty((len(X), len(months)))
for i, (eps_m, ds, tilt, dsub, thr) in enumerate(X):
    Fs = (1 + np.cos(np.radians(tilt))) / 2
    Td = Td_qm if dsub < 0.5 else Td_raw
    Ts_c = Tm - ds
    Ts = Ts_c + 273.15
    drho = esat(Td) * 100 / (RV * Ta) - esat(Ts_c) * 100 / (RV * Ts)
    q_lat = th["f_dew"] * LV * h_m * np.clip(drho, 0, None)
    num = (th["C"] * 1e3 * dTdt + eps_m * SIGMA * (Ts ** 4 - (1 - Fs) * Ta ** 4) + EPS_B * SIGMA * (Ts ** 4 - Ta ** 4)
           + h_c * (Ts - Ta) - q_lat)
    eps = num / (eps_m * SIGMA * Fs * Ta ** 4)
    m = rain_mask(thr)
    Y[i] = np.bincount(codes[m], weights=eps[m], minlength=len(months)) / np.bincount(codes[m], minlength=len(months))

rows = []
for j, mo in enumerate(months):
    Si = sobol.analyze(problem, Y[:, j], calc_second_order=False, seed=1)
    for k, name in enumerate(problem["names"]):
        rows.append({"month": str(mo), "input": name, "S1": Si["S1"][k], "S1_conf": Si["S1_conf"][k],
                     "ST": Si["ST"][k], "ST_conf": Si["ST_conf"][k]})
res = pd.DataFrame(rows)
res.to_csv(os.path.join(WORK, "sobol.csv"), index=False)
agg = res.groupby("input")[["S1", "ST"]].agg(["mean", "min", "max"])
print(agg.round(3))
spread = pd.DataFrame({"month": [str(m) for m in months], "mean": Y.mean(0), "sd": Y.std(0),
                       "q05": np.quantile(Y, 0.05, axis=0), "q95": np.quantile(Y, 0.95, axis=0)})
spread.to_csv(os.path.join(WORK, "sobol_output_spread.csv"), index=False)
print(spread.round(4))
json.dump({"n_eval": int(len(X)), "n_months": int(len(months))}, open(os.path.join(WORK, "stats_sobol.json"), "w"))

