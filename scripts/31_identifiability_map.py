"""Identifiability map, parameter stability, level-versus-anomaly sensitivity and residual structure (reviewer analyses).

1. Stability: the laws of the Year 1 and Year 2 fits are applied to the same hours; if p, c_m and delta_s compensate, the two laws
   agree although the parameters differ. Cloud statistics of the two years are given as context.
2. Identifiability map (hold-out hours, wind tercile x sky class): change of the closing emissivity for a +1 prior-SD shift of a_h,
   b_h and delta_s, and the bias and RMSE of the synthetic retrieval (end-to-end base replicates) in the same strata.
3. Level versus anomaly: for each perturbation, the shift of the mean closing emissivity (absolute level) and the RMSE of the
   change in its within-night anomalies (hourly value minus the night mean); for the synthetic retrieval, the RMSE before and after
   removing the replicate-mean and the night-mean error.
4. Residual structure of Eq. (9) at the posterior means, Year 1: lag-1 autocorrelation within nights and mean and SD by wind tercile
   and sky class.
Outputs: work/stab_law.csv, stab_cloud.csv, identmap.csv, level_anomaly.csv, synth_anomaly.csv, resid_structure.csv."""
import glob
import json
import os

import jax.numpy as jnp
import numpy as np
import pandas as pd

from common import SIGMA, WORK
import model as M

hr = pd.read_pickle(os.path.join(WORK, "hourly.pkl"))
pre = json.load(open(os.path.join(WORK, "stats_preprocess.json")))
Fs = (1 + np.cos(np.radians(pre["tilt_fit"]))) / 2
lt = hr.index + pd.Timedelta(hours=7)
use = hr["use"].values & hr["regime"].notna().values
Y1 = use & (lt >= "2024-09-01") & (lt < "2025-09-01")
Y2 = use & (lt >= "2025-09-01")
P = {s: dict(np.load(os.path.join(WORK, f"posterior_{s}.npz"))) for s in ("fwd", "rev")}
night = pd.Series((lt - pd.Timedelta(hours=12)).normalize(), index=hr.index)


def sky(N):
    return np.where(N < 0.3, "clear", np.where(N > 0.7, "overcast", "partly cloudy"))


# ---------------- 1. stability of the law between the two fits ----------------
def law(p, H):
    r = H["regime"].values.astype(int)
    return np.mean([np.asarray(M.eps_allsky(jnp.asarray(H["tcwv"].values), M.n_eff(jnp.asarray(H["tcc"].values),
                    jnp.asarray(H["lcc"].values), p["c_m"][i]), jnp.asarray(H["dTinv"].values), p["a_r"][i][r], p["b_r"][i][r],
                    p["p"][i], p["kappa"][i])) for i in range(0, len(p["p"]), 40)], axis=0)


Hall = hr[use]
Lf, Lr = law(P["fwd"], Hall), law(P["rev"], Hall)
d = Lr - Lf
sk = sky(Hall["tcc"].values)
rows = [{"hours": "all", "n": len(d), "mean_rev_minus_fwd": d.mean(), "rmse_rev_minus_fwd": np.sqrt(np.mean(d ** 2)),
         "corr": np.corrcoef(Lf, Lr)[0, 1]}]
for g in ("clear", "partly cloudy", "overcast"):
    m = sk == g
    rows.append({"hours": g, "n": int(m.sum()), "mean_rev_minus_fwd": d[m].mean(), "rmse_rev_minus_fwd": np.sqrt(np.mean(d[m] ** 2)),
                 "corr": np.corrcoef(Lf[m], Lr[m])[0, 1]})
pd.DataFrame(rows).to_csv(os.path.join(WORK, "stab_law.csv"), index=False)
crow = []
for nm, m in (("Year 1", Y1), ("Year 2", Y2)):
    H = hr[m]
    crow.append({"period": nm, "n": int(m.sum()), "mean_tcc": H["tcc"].mean(), "frac_overcast": (H["tcc"] > 0.7).mean(),
                 "frac_clear": (H["tcc"] < 0.3).mean(), "mean_lcc_share": (H["lcc"] / H["tcc"].clip(lower=1e-3)).clip(upper=1).mean(),
                 "mean_tcwv": H["tcwv"].mean()})
pd.DataFrame(crow).to_csv(os.path.join(WORK, "stab_cloud.csv"), index=False)
print(pd.DataFrame(rows).round(4).to_string()); print(pd.DataFrame(crow).round(3).to_string())

# ---------------- closing emissivity on the hold-out hours ----------------
post = P["fwd"]
th0 = {k: float(np.mean(post[k])) for k in ["eps_m", "C", "a_h", "b_h", "n_h", "delta_s", "f_dew"]}
H = hr[Y2]


def eps_close(th, dTa=0.0):
    Ta = H["Ta"].values + dTa
    Ts = jnp.asarray(H["Tm"].values) - th["delta_s"]
    q0, qc, ql, _ = M.fluxes(Ts, jnp.asarray(Ta), jnp.asarray(H["v"].values), jnp.asarray(H["Td"].values),
                             jnp.asarray(H["p"].values), 0.0, th, Fs)
    num = th["C"] * 1e3 * H["dTdt"].values + np.asarray(q0) + np.asarray(qc) - np.asarray(ql)
    return num / (th["eps_m"] * SIGMA * Fs * (Ta + 273.15) ** 4)


e0 = eps_close(th0)
SH = {"a_h +3 W m-2 K-1": th0 | {"a_h": th0["a_h"] + 3.0}, "b_h +2": th0 | {"b_h": th0["b_h"] + 2.0},
      "delta_s +0.3 K": th0 | {"delta_s": th0["delta_s"] + 0.3}, "C x exp(0.3)": th0 | {"C": th0["C"] * np.exp(0.3)},
      "eps_m +0.03": th0 | {"eps_m": th0["eps_m"] + 0.03}, "roof +1 K": th0 | {"dT_roof": 1.0}, "roof -1 K": th0 | {"dT_roof": -1.0}}
de = {k: eps_close(t) - e0 for k, t in SH.items()}
DR = pd.read_csv(os.path.join(WORK, "station_drift.csv")).set_index("channel")
de[f"air temperature {DR.loc['Air temperature (K)', 'change']:+.2f} K"] = eps_close(th0, DR.loc["Air temperature (K)", "change"]) - e0

# ---------------- 2. identifiability map ----------------
v = H["v"].values
vt = np.quantile(v, [1 / 3, 2 / 3])
wcls = np.where(v < vt[0], "calm", np.where(v < vt[1], "moderate", "windy"))
scls = sky(H["tcc"].values)
reps = [dict(np.load(f)) for f in sorted(glob.glob(os.path.join(WORK, "e2e_hourly", "base2_*.npz")))]
sv = np.concatenate([z["v"] for z in reps]); sN = np.concatenate([z["N"] for z in reps])
se = np.concatenate([z["ret_mu"] - z["truth"] for z in reps])
swc = np.where(sv < vt[0], "calm", np.where(sv < vt[1], "moderate", "windy"))
ssk = sky(sN)
mrows = []
for w_ in ("calm", "moderate", "windy"):
    for s_ in ("clear", "partly cloudy", "overcast"):
        m, ms = (wcls == w_) & (scls == s_), (swc == w_) & (ssk == s_)
        mrows.append({"wind": w_, "sky": s_, "n_real": int(m.sum()), "d_eps_a_h": de["a_h +3 W m-2 K-1"][m].mean(),
                      "d_eps_b_h": de["b_h +2"][m].mean(), "d_eps_delta_s": de["delta_s +0.3 K"][m].mean(),
                      "n_synth": int(ms.sum()), "synth_bias": se[ms].mean(), "synth_rmse": np.sqrt(np.mean(se[ms] ** 2))})
mp = pd.DataFrame(mrows)
mp.to_csv(os.path.join(WORK, "identmap.csv"), index=False)
json.dump({"v_terciles": vt.tolist()}, open(os.path.join(WORK, "identmap_meta.json"), "w"))
print(mp.round(4).to_string())

# ---------------- 3. level versus anomaly ----------------
nh = night[Y2].values


def anom(x):
    return x - pd.Series(x).groupby(nh).transform("mean").values


lrows = [{"perturbation": k, "level_shift": float(np.mean(x)), "anomaly_rmse": float(np.sqrt(np.mean(anom(x) ** 2))),
          "anomaly_corr": float(np.corrcoef(anom(e0), anom(e0 + x))[0, 1])} for k, x in de.items()]
pd.DataFrame(lrows).to_csv(os.path.join(WORK, "level_anomaly.csv"), index=False)
print(pd.DataFrame(lrows).round(4).to_string())
# synthetic hold-out hours, rebuilt exactly as in 06d_end_to_end.py (hour-ending groups with >= 10 samples from Year 2)
from prep5 import load_segments                                    # noqa: E402
S5 = load_segments()
codes5, hours5 = pd.factorize(S5.index.ceil("1h"))
nh5 = np.bincount(codes5)
test5 = np.asarray((hours5 + pd.Timedelta(hours=7)) >= "2025-09-01") & (nh5 >= 10)
night5 = np.asarray((hours5[test5] + pd.Timedelta(hours=7) - pd.Timedelta(hours=12)).normalize())


def anom5(x):
    return x - pd.Series(x).groupby(night5).transform("mean").values


srows = []
for z, f_ in zip(reps, sorted(glob.glob(os.path.join(WORK, "e2e_hourly", "base2_*.npz")))):
    assert len(z["truth"]) == len(night5)
    e = z["ret_mu"] - z["truth"]
    ea = anom5(z["ret_mu"]) - anom5(z["truth"])                   # error of the within-night anomalies
    srows.append({"rep": int(os.path.basename(f_)[6:9]), "rmse": np.sqrt(np.mean(e ** 2)),
                  "rmse_minus_rep_bias": np.std(e), "rmse_within_night_anomaly": np.sqrt(np.mean(ea ** 2)),
                  "corr_within_night_anomaly": np.corrcoef(anom5(z["ret_mu"]), anom5(z["truth"]))[0, 1],
                  "truth_anomaly_sd": np.std(anom5(z["truth"])), "truth_sd": np.std(z["truth"]),
                  # the law part of the anomalies is shared by construction; the residual part (truth minus law) is what the
                  # retrieval adds, so its anomalies are scored separately
                  "corr_residual_anomaly": np.corrcoef(anom5(z["ret_mu"] - z["law_mu"]), anom5(z["truth"] - z["truth_law"]))[0, 1],
                  "residual_anomaly_sd": np.std(anom5(z["truth"] - z["truth_law"]))})
sa = pd.DataFrame(srows)
sa.to_csv(os.path.join(WORK, "synth_anomaly.csv"), index=False)
print(sa.mean().round(4).to_string())

# ---------------- 4. residual structure of Eq. (9) ----------------
th1 = {k: float(np.mean(P["fwd"][k])) for k in ["eps_m", "C", "a_h", "b_h", "n_h", "delta_s", "f_dew"]}
Hy = hr[Y1]
pf = P["fwd"]
eps = np.asarray(M.eps_allsky(jnp.asarray(Hy["tcwv"].values), M.n_eff(jnp.asarray(Hy["tcc"].values), jnp.asarray(Hy["lcc"].values),
                 float(pf["c_m"].mean())), jnp.asarray(Hy["dTinv"].values), pf["a_r"].mean(0)[Hy["regime"].values.astype(int)],
                 pf["b_r"].mean(0)[Hy["regime"].values.astype(int)], float(pf["p"].mean()), float(pf["kappa"].mean())))
q0, qc, ql, G = M.fluxes(jnp.asarray(Hy["Tm"].values) - th1["delta_s"], jnp.asarray(Hy["Ta"].values), jnp.asarray(Hy["v"].values),
                         jnp.asarray(Hy["Td"].values), jnp.asarray(Hy["p"].values), jnp.asarray(eps), th1, Fs)
r = (th1["C"] * 1e3 * Hy["dTdt"].values + np.asarray(q0) + np.asarray(qc) - np.asarray(ql)) / np.asarray(G)
# lag-1 pairs only between consecutive hours (gaps and night boundaries excluded)
contig =(pd.Series(Hy.index).diff().dt.total_seconds().values == 3600)
r0, r1 = r[:-1][contig[1:]], r[1:][contig[1:]]
vy = Hy["v"].values
vty = np.quantile(vy, [1 / 3, 2 / 3])
out = [{"group": "all", "n": len(r), "mean_K": r.mean(), "sd_K": r.std(), "lag1_autocorr": float(np.corrcoef(r0, r1)[0, 1]),
        "corr_with_wind": float(np.corrcoef(r, vy)[0, 1])}]
for nm, m in [("calm", vy < vty[0]), ("moderate", (vy >= vty[0]) & (vy < vty[1])), ("windy", vy >= vty[1])] + \
             [(g, sky(Hy["tcc"].values) == g) for g in ("clear", "partly cloudy", "overcast")]:
    out.append({"group": nm, "n": int(m.sum()), "mean_K": r[m].mean(), "sd_K": r[m].std()})
pd.DataFrame(out).to_csv(os.path.join(WORK, "resid_structure.csv"), index=False)
print(pd.DataFrame(out).round(3).to_string())
