"""Level and within-night anomaly of the retrieval when the truth or the Stage 1 likelihood differs from the adopted model.

1. Synthetic: for each end-to-end variant (structural perturbation of the truth, heat-balance-space and AR(1) likelihoods) the
   retrieval is scored against its truth and paired with the base replicates of the same IDs: bias, RMSE, RMSE of the within-night
   anomalies, their correlation with the truth, and the same correlation for the departures from the law.
2. Real hold-out hours: the closing emissivity at the posterior means of the alternative Year 1 fits against the adopted fit.
Outputs: work/synth_anomaly_variants.csv, work/real_anomaly_variants.csv."""
import glob
import json
import os

import jax.numpy as jnp
import numpy as np
import pandas as pd

from common import SIGMA, WORK
from prep5 import load_segments
import model as M

# synthetic hold-out hours, rebuilt exactly as in 06d_end_to_end.py
S5 = load_segments()
codes5, hours5 = pd.factorize(S5.index.ceil("1h"))
nh5 = np.bincount(codes5)
test5 = np.asarray((hours5 + pd.Timedelta(hours=7)) >= "2025-09-01") & (nh5 >= 10)
night5 = np.asarray((hours5[test5] + pd.Timedelta(hours=7) - pd.Timedelta(hours=12)).normalize())


def anom(x, g):
    return x - pd.Series(np.asarray(x)).groupby(g).transform("mean").values


def score(f):
    z = dict(np.load(f))
    assert len(z["truth"]) == len(night5)
    e = z["ret_mu"] - z["truth"]
    a, t = anom(z["ret_mu"], night5), anom(z["truth"], night5)
    ar, tr = anom(z["ret_mu"] - z["law_mu"], night5), anom(z["truth"] - z["truth_law"], night5)
    return {"bias": e.mean(), "rmse": np.sqrt(np.mean(e ** 2)), "anom_rmse": np.sqrt(np.mean((a - t) ** 2)),
            "anom_r": np.corrcoef(a, t)[0, 1], "anom_slope": np.polyfit(t, a, 1)[0], "resid_r": np.corrcoef(ar, tr)[0, 1],
            "truth_anom_sd": t.std()}


rows = []
for var, lab in (("struct", "Structural perturbation of the truth"), ("ar1", "AR(1) likelihood"),
                 ("fluxlik", "Heat-balance-space likelihood")):
    fs = sorted(glob.glob(os.path.join(WORK, "e2e_hourly", f"{var}_*.npz")))
    ids = [int(os.path.basename(f)[:-4].split("_")[1]) for f in fs]
    V = pd.DataFrame([score(f) for f in fs])
    B = pd.DataFrame([score(os.path.join(WORK, "e2e_hourly", f"base2_{i:03d}.npz")) for i in ids])
    for nm, D in (("adopted", B), ("variant", V)):
        rows.append({"variant": lab, "case": nm, "n_reps": len(ids)} | D.mean().to_dict() | {"anom_rmse_max": D["anom_rmse"].max()})
out = pd.DataFrame(rows)
out.to_csv(os.path.join(WORK, "synth_anomaly_variants.csv"), index=False)
print(out.round(4).to_string())

# real hold-out hours
hr = pd.read_pickle(os.path.join(WORK, "hourly.pkl"))
Fs = (1 + np.cos(np.radians(json.load(open(os.path.join(WORK, "stats_preprocess.json")))["tilt_fit"]))) / 2
lt = hr.index + pd.Timedelta(hours=7)
H = hr[hr["use"].values & hr["regime"].notna().values & (lt >= "2025-09-01")]
nt = np.asarray((H.index + pd.Timedelta(hours=7) - pd.Timedelta(hours=12)).normalize())


def closing(tag):
    p = dict(np.load(os.path.join(WORK, f"posterior_fwd{tag}.npz")))
    th = {k: float(np.mean(p[k])) for k in ["eps_m", "C", "a_h", "b_h", "n_h", "delta_s", "f_dew"]}
    Ts = jnp.asarray(H["Tm"].values) - th["delta_s"]
    q0, qc, ql, _ = M.fluxes(Ts, jnp.asarray(H["Ta"].values), jnp.asarray(H["v"].values), jnp.asarray(H["Td"].values),
                             jnp.asarray(H["p"].values), 0.0, th, Fs)
    return (th["C"] * 1e3 * H["dTdt"].values + np.asarray(q0) + np.asarray(qc) - np.asarray(ql)) / \
        (th["eps_m"] * SIGMA * Fs * (H["Ta"].values + 273.15) ** 4)


e0 = closing("")
a0 = anom(e0, nt)
rr = []
for tag, lab in (("_wideprior", "Wide priors on C, a_{h}, b_{h}"), ("_ar1", "AR(1) likelihood"),
                 ("_fluxlik", "Heat-balance-space likelihood")):
    e = closing(tag)
    a = anom(e, nt)
    rr.append({"fit": lab, "n": len(H), "level_shift": np.mean(e - e0), "anomaly_rmse": np.sqrt(np.mean((a - a0) ** 2)),
               "anomaly_corr": np.corrcoef(a, a0)[0, 1], "anomaly_sd": a.std(), "anomaly_sd_adopted": a0.std()})
rr = pd.DataFrame(rr)
rr.to_csv(os.path.join(WORK, "real_anomaly_variants.csv"), index=False)
print(rr.round(4).to_string())
