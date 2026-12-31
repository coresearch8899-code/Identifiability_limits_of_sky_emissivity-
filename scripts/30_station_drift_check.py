"""Stability of the uncalibrated station sensors against ERA5 (reviewer analysis).

No calibration record exists, so the station channels were compared with the collocated ERA5 values over the record. ERA5 is
not a calibration standard: the test detects a change in the station-minus-ERA5 difference between the same calendar months
of Year 1 and of the following year, not an absolute error. Nocturnal screened hours only; 90% intervals from resampling
whole nights. The mean difference is reported as well, but it contains site representativeness and ERA5 error.
Output: work/station_drift.csv."""
import json
import os

import jax.numpy as jnp
import numpy as np
import pandas as pd

from common import SIGMA, WORK
import model as M

hr = pd.read_pickle(os.path.join(WORK, "hourly.pkl"))
hr = hr[hr["use"].values].copy()
lt = hr.index + pd.Timedelta(hours=7)
hr["night"] = (lt - pd.Timedelta(hours=12)).normalize()
y1 = (lt >= "2024-09-01") & (lt < "2025-09-01")
y2 = (lt >= "2025-09-01") & (lt < "2026-09-01")               # same calendar months as Year 1, so the seasonal cycle cancels
unsat = hr["RH"].values < 99.0
CH = [("Air temperature (K)", hr["Ta"] - hr["t2m"], np.ones(len(hr), bool)),
      ("Dew point, unsaturated hours (K)", hr["Td_st"] - hr["d2m"], unsat),
      ("Wind speed, station minus ERA5 10 m (m/s)", hr["v"] - hr["ws10"], np.ones(len(hr), bool)),
      ("Pressure (hPa)", hr["p"] - hr["sp"] / 100.0, np.ones(len(hr), bool))]
rng = np.random.default_rng(30)
rows = []
for nm, d, m in CH:
    ok = m & d.notna().values
    a = pd.DataFrame({"d": d[ok & y1].values, "n": hr["night"][ok & y1].values})
    b = pd.DataFrame({"d": d[ok & y2].values, "n": hr["night"][ok & y2].values})
    na, nb = a.groupby("n")["d"].agg(["sum", "count"]).values, b.groupby("n")["d"].agg(["sum", "count"]).values
    boot = []
    for _ in range(2000):
        ia, ib = rng.integers(0, len(na), len(na)), rng.integers(0, len(nb), len(nb))
        boot.append(nb[ib, 0].sum() / nb[ib, 1].sum() - na[ia, 0].sum() / na[ia, 1].sum())
    rows.append({"channel": nm, "mean_diff_year1": a["d"].mean(), "mean_diff_following": b["d"].mean(),
                 "change": b["d"].mean() - a["d"].mean(), "q05": float(np.percentile(boot, 5)), "q95": float(np.percentile(boot, 95)),
                 "n_year1": len(a), "n_following": len(b)})
tab = pd.DataFrame(rows)

# effect on the emissivity that closes Eq. (1) (closed form, Eq. (2) linear in eps_sky; posterior means, Year 2 hours) of shifting one
# forcing channel by the change found above
post = dict(np.load(os.path.join(WORK, "posterior_fwd.npz")))
pre = json.load(open(os.path.join(WORK, "stats_preprocess.json")))
Fs = (1 + np.cos(np.radians(pre["tilt_fit"]))) / 2
th = {k: float(np.mean(post[k])) for k in ["eps_m", "C", "a_h", "b_h", "n_h", "delta_s", "f_dew"]}
H = hr[(lt >= "2025-09-01") & hr["regime"].notna().values]


def eps_close(Ta, v, Td):
    Ts = jnp.asarray(H["Tm"].values) - th["delta_s"]
    q0, qc, ql, _ = M.fluxes(Ts, jnp.asarray(Ta), jnp.asarray(v), jnp.asarray(Td), jnp.asarray(H["p"].values), 0.0, th, Fs)
    num = th["C"] * 1e3 * H["dTdt"].values + np.asarray(q0) + np.asarray(qc) - np.asarray(ql)
    return num / (th["eps_m"] * SIGMA * Fs * (Ta + 273.15) ** 4)


Ta, v, Td = H["Ta"].values, H["v"].values, H["Td"].values
e0 = eps_close(Ta, v, Td)
tab["d_eps_for_change"] = [float(np.mean(eps_close(Ta + tab.loc[0, "change"], v, Td) - e0)),
                           float(np.mean(eps_close(Ta, v, Td + tab.loc[1, "change"]) - e0)),
                           float(np.mean(eps_close(Ta, v + tab.loc[2, "change"], Td) - e0)), np.nan]
tab.to_csv(os.path.join(WORK, "station_drift.csv"), index=False)
print(tab.round(3).to_string())
