"""Sensitivity to the number of monsoon regimes and to the cloud treatment of the benchmarks.

Part A (prepare): GMM classifications with K = 3, 5 and 6 on the same daily ERA5 features as 04_regimes.py, written to
hourly.pkl as columns regime_K3, regime_K5, regime_K6 (the adopted column 'regime' is untouched). Stage 1 is then refitted
with REGIME_COL=regime_K3 ... and REGIME_COL=pooled (one regime) by 05_fit_bayes.py with FIT_TAG=_K3 ... _pooled.

Part B (score, after the fits): the law of every fit and the six classical clear-sky formulas combined with the law's own
cloud and inversion treatment (effective cloud fraction, exponent p, inversion term, posterior means of the adopted fit) are
scored on the hold-out year against ERA5, CERES and MERRA-2.

usage: py 28_regime_sensitivity.py prepare | score"""
import glob
import os
import sys

import jax.numpy as jnp
import numpy as np
import pandas as pd
import xarray as xr
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import StandardScaler

from ceres import aligned
from common import SIGMA, WORK, esat
import model as M

mode = sys.argv[1] if len(sys.argv) > 1 else "score"
HR = os.path.join(WORK, "hourly.pkl")

if mode == "prepare":
    hr = pd.read_pickle(HR)
    era = pd.read_pickle(os.path.join(WORK, "era5_site_hourly.pkl"))
    feat = ["u850", "v850", "tcwv", "tcc"]
    loc = era[feat].copy()
    loc.index = loc.index + pd.Timedelta(hours=7)
    daily = loc.resample("1D").mean().dropna()
    X = StandardScaler().fit_transform(daily.values)
    day_local = (hr.index - pd.Timedelta(hours=1) + pd.Timedelta(hours=7)).normalize()
    for K in (3, 5, 6):
        g = GaussianMixture(K, covariance_type="full", n_init=10, random_state=42).fit(X)
        lab = g.predict(X)
        order = np.argsort([daily["tcwv"].values[lab == r].mean() for r in range(K)])
        remap = {old: new for new, old in enumerate(order)}
        hr[f"regime_K{K}"] = pd.Series([remap[l] for l in lab], index=daily.index).reindex(day_local).values
        print(K, np.bincount([remap[l] for l in lab]))
    hr.to_pickle(HR)
    print("days:", len(daily), daily.index[0].date(), daily.index[-1].date())
    sys.exit()

# ---------------- score ----------------
hr = pd.read_pickle(HR)
ev = pd.read_pickle(os.path.join(WORK, "hourly_eval_fwd.pkl"))
ev = ev[ev["sel"]]
H = hr.loc[ev.index]
TaK = H["Ta"].values + 273.15
L = SIGMA * TaK ** 4
m2f = sorted(glob.glob(os.path.join(WORK, "merra2", "m2rad_*.nc4")))
lw = xr.concat([xr.open_dataset(f)[["LWGAB", "EMIS"]].sel(lat=20.0, lon=100.0, method="nearest").load() for f in m2f], "time")
m2 = (lw["LWGAB"] / lw["EMIS"]).to_series()
m2.index = m2.index + pd.Timedelta(minutes=30)
REFS = {"ERA5": ev["ref"].values, "CERES": aligned("site")["lw"].reindex(ev.index).values / L, "MERRA-2": m2.reindex(ev.index).values / L}


def score(name, e, group):
    row = {"group": group, "estimate": name}
    for k, ref in REFS.items():
        ok = np.isfinite(ref) & np.isfinite(e)
        d = e[ok] - ref[ok]
        row[f"RMSE_{k}"] = float(np.sqrt(np.mean(d ** 2)))
        row[f"MBE_{k}"] = float(d.mean())
    return row


rows = []
for tag, col, lab in [("", "regime", "K = 4 (adopted)"), ("_K3", "regime_K3", "K = 3"), ("_K5", "regime_K5", "K = 5"),
                      ("_K6", "regime_K6", "K = 6"), ("_pooled", None, "Pooled (K = 1)")]:
    fn = os.path.join(WORK, f"posterior_fwd{tag}.npz")
    if not os.path.exists(fn):
        continue
    p = dict(np.load(fn))
    r = np.zeros(len(H), int) if col is None else H[col].values.astype(int)
    law = np.mean([np.asarray(M.eps_allsky(jnp.asarray(H["tcwv"].values),
                                           M.n_eff(jnp.asarray(H["tcc"].values), jnp.asarray(H["lcc"].values), p["c_m"][i]),
                                           jnp.asarray(H["dTinv"].values), p["a_r"][i][r], p["b_r"][i][r], p["p"][i], p["kappa"][i]))
                   for i in range(0, len(p["p"]), 40)], axis=0)
    rows.append(score(lab, law, "Regime sensitivity of the law"))

# classical clear-sky formulas with the law's own cloud and inversion treatment
pm = {k: float(np.mean(v)) for k, v in dict(np.load(os.path.join(WORK, "posterior_fwd.npz"))).items() if np.ndim(v) == 1}
e = esat(H["Td"].values)
w = 46.5 * e / TaK
CLR = {"Brunt": 0.52 + 0.065 * np.sqrt(e), "Swinbank": 9.365e-6 * TaK ** 2,
       "Idso-Jackson": 1 - 0.261 * np.exp(-7.77e-4 * (273.0 - TaK) ** 2), "Brutsaert": 1.24 * (e / TaK) ** (1 / 7),
       "Prata": 1 - (1 + w) * np.exp(-np.sqrt(1.2 + 3.0 * w)),
       "Dilley-O'Brien": (59.38 + 113.7 * (TaK / 273.16) ** 6 + 96.96 * np.sqrt(465 * e / TaK / 25)) / L}
N = np.clip(H["tcc"].values, 0, 1)
Ne = np.asarray(M.n_eff(jnp.asarray(H["tcc"].values), jnp.asarray(H["lcc"].values), pm["c_m"]))
Np = np.clip(Ne, 1e-6, 1) ** pm["p"]
for k, v in CLR.items():
    rows.append(score(k + " + CD", N + (1 - N) * v, "Classical, total-cloud correction"))
    rows.append(score(k + " + law cloud term", v * (1 - Np) + Np * (1 + pm["kappa"] * H["dTinv"].values),
                      "Classical, cloud and inversion treatment of the law"))
out = pd.DataFrame(rows)
out.to_csv(os.path.join(WORK, "regime_benchmark_sensitivity.csv"), index=False)
print(out.round(4).to_string())
