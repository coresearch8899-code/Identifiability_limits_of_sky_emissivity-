"""Recalibration of the hourly retrieval and law intervals with the end-to-end synthetic test (Section 2.4).

The synthetic error of the hourly mean is split into a replicate-level calibration error b (common to all hours of
a replicate, the bias inherited from Stage 1) and an hourly part. The hourly standard deviation is replaced by
    sigma_tot^2 = (k * sigma_ret)^2 + s_cal^2,
with k the spread of the hourly standardised errors after removing b and s_cal the root-mean-square of b. Both are
estimated on replicates 0-24 only and assessed on replicates 25-49, which played no part in the estimate. No bias
correction is applied, because the bias found in the synthetic world need not hold for the real calibration.
Outputs: work/recal_params.json, recal_eval.csv, recal_strata.csv, recal_real.csv."""
import glob
import json
import os
import sys

import numpy as np
import pandas as pd
from scipy.stats import norm

from ceres import aligned
from common import SIGMA, WORK

Z90, Z50 = norm.ppf(0.95), norm.ppf(0.75)
files = sorted(glob.glob(os.path.join(WORK, "e2e_hourly", "base2_*.npz")))
reps = {int(os.path.basename(f)[6:9]): dict(np.load(f)) for f in files}
CAL = [r for r in reps if r < 25]
FORCING = all("v" in z and "TaK" in z for z in reps.values())   # station forcing is absent from the public package
EVA = [r for r in reps if r >= 25]
print("replicates:", len(reps), "calibration", len(CAL), "evaluation", len(EVA))


def fit(rs, mu, sd, truth="truth"):
    """k from the within-replicate standardised errors; s_cal chosen so that the pooled 90% coverage on the
    calibration replicates is 90% (bisection)."""
    b = np.array([np.mean(reps[r][mu] - reps[r][truth]) for r in rs])
    z = np.concatenate([(reps[r][mu] - reps[r][truth] - bb) / reps[r][sd] for r, bb in zip(rs, b)])
    k = float(np.std(z))
    e = np.concatenate([reps[r][mu] - reps[r][truth] for r in rs])
    s = np.concatenate([reps[r][sd] for r in rs])
    lo, hi = 0.0, 0.2
    for _ in range(60):
        c = 0.5 * (lo + hi)
        if np.mean(np.abs(e) <= Z90 * np.sqrt((k * s) ** 2 + c ** 2)) < 0.90:
            lo = c
        else:
            hi = c
    return {"k": k, "s_cal": float(hi), "rms_bias": float(np.sqrt(np.mean(b ** 2))), "mean_bias": float(b.mean()),
            "sd_bias": float(b.std())}


def score(e, s):
    return {"MBE": float(e.mean()), "RMSE": float(np.sqrt(np.mean(e ** 2))), "cov50": float(np.mean(np.abs(e) <= Z50 * s)),
            "cov90": float(np.mean(np.abs(e) <= Z90 * s)), "width90": float(np.mean(2 * Z90 * s))}


post = dict(np.load(os.path.join(WORK, "posterior_fwd.npz")))
TRUE = {k: float(np.mean(post[k])) for k in ["eps_m", "a_h", "b_h", "n_h"]}
# k and s_cal are estimated on the calibration replicates only and frozen before the held-out replicates are scored
P = {"retrieval": fit(CAL, "ret_mu", "ret_sd"), "law": fit(CAL, "law_mu", "law_sd")}
json.dump(P | {"n_cal": len(CAL), "n_eval": len(EVA)}, open(os.path.join(WORK, "recal_params.json"), "w"), indent=1)
print(json.dumps(P, indent=1))

# ---------------- evaluation replicates: before and after ----------------
rows, strata_rows = [], []
for name, mu, sd in [("retrieval", "ret_mu", "ret_sd"), ("law", "law_mu", "law_sd")]:
    p = P[name]
    e = np.concatenate([reps[r][mu] - reps[r]["truth"] for r in EVA])
    s0 = np.concatenate([reps[r][sd] for r in EVA])
    s1 = np.sqrt((p["k"] * s0) ** 2 + p["s_cal"] ** 2)
    per_rep = [score(reps[r][mu] - reps[r]["truth"], np.sqrt((p["k"] * reps[r][sd]) ** 2 + p["s_cal"] ** 2))["cov90"] for r in EVA]
    rows.append({"estimate": name, "intervals": "original"} | score(e, s0))
    rows.append({"estimate": name, "intervals": "recalibrated"} | score(e, s1) |
                {"cov90_rep_p10": float(np.percentile(per_rep, 10)), "cov90_rep_p90": float(np.percentile(per_rep, 90))})
    if not FORCING:
        continue
    # strata: wind (conductance), precipitable water, sky
    v = np.concatenate([reps[r]["v"] for r in EVA])
    w = np.concatenate([reps[r]["w"] for r in EVA])
    N = np.concatenate([reps[r]["N"] for r in EVA])
    vt, wt = np.quantile(v, [1 / 3, 2 / 3]), np.quantile(w, [1 / 3, 2 / 3])
    groups = {f"Wind: calm (< {vt[0]:.1f} m/s)": v < vt[0], f"Wind: moderate": (v >= vt[0]) & (v < vt[1]),
              f"Wind: windy (>= {vt[1]:.1f} m/s)": v >= vt[1], f"w: low (< {wt[0]:.1f} cm)": w < wt[0],
              "w: middle": (w >= wt[0]) & (w < wt[1]), f"w: high (>= {wt[1]:.1f} cm)": w >= wt[1],
              "Sky: clear (N < 0.3)": N < 0.3, "Sky: partly cloudy": (N >= 0.3) & (N <= 0.7), "Sky: overcast (N > 0.7)": N > 0.7}
    # convective conductance with the true (Year 1) parameters, the quantity through which wind enters the confounding
    G = 4 * (TRUE["eps_m"] + 0.90) * SIGMA * np.concatenate([reps[r]["TaK"] for r in EVA]) ** 3 + TRUE["a_h"] + \
        TRUE["b_h"] * np.clip(v, 1e-3, None) ** TRUE["n_h"]
    gt = np.quantile(G, [1 / 3, 2 / 3])
    groups |= {f"Conductance: low (< {gt[0]:.0f} W m-2 K-1)": G < gt[0], "Conductance: middle": (G >= gt[0]) & (G < gt[1]),
               f"Conductance: high (>= {gt[1]:.0f} W m-2 K-1)": G >= gt[1]}
    for g, msk in groups.items():
        a, b = score(e[msk], s0[msk]), score(e[msk], s1[msk])
        strata_rows.append({"estimate": name, "stratum": g, "n": int(msk.sum()), "MBE": a["MBE"], "RMSE": a["RMSE"],
                            "cov50_original": a["cov50"], "cov50_recalibrated": b["cov50"], "cov90_original": a["cov90"],
                            "cov90_recalibrated": b["cov90"], "width90_recalibrated": b["width90"]})
ev_tab = pd.DataFrame(rows)
ev_tab.to_csv(os.path.join(WORK, "recal_eval.csv"), index=False)

# ---------------- several nominal levels, with replicate-block bootstrap intervals ----------------
LEVELS = [0.5, 0.8, 0.9, 0.95]
rng = np.random.default_rng(25)
lev_rows = []
for name, mu, sd in [("retrieval", "ret_mu", "ret_sd"), ("law", "law_mu", "law_sd")]:
    p = P[name]
    per = {r: (reps[r][mu] - reps[r]["truth"], reps[r][sd]) for r in EVA}
    for lab, f_s in [("original", lambda s: s), ("recalibrated", lambda s: np.sqrt((p["k"] * s) ** 2 + p["s_cal"] ** 2))]:
        for lev in LEVELS:
            zq = norm.ppf(0.5 + lev / 2)
            cov_r = np.array([np.mean(np.abs(e) <= zq * f_s(s)) for e, s in per.values()])
            n_r = np.array([len(e) for e, _ in per.values()])
            wid = np.mean(np.concatenate([2 * zq * f_s(s) for _, s in per.values()]))
            boot = [np.sum(cov_r[i] * n_r[i]) / np.sum(n_r[i]) for i in
                    (rng.integers(0, len(cov_r), len(cov_r)) for _ in range(2000))]
            lev_rows.append({"estimate": name, "intervals": lab, "nominal": lev, "coverage": float(np.sum(cov_r * n_r) / n_r.sum()),
                             "q05": float(np.percentile(boot, 5)), "q95": float(np.percentile(boot, 95)), "mean_width": float(wid)})
# recalibrated intervals (k, s_cal frozen from the calibration replicates) under the combined structural perturbation, paired
# with the model-consistent truth on the same replicate IDs; IDs < 25 share their seeds with the calibration cohort (only their
# model-consistent version entered k and s_cal), IDs >= 25 are held out
srows = []
for f_ in sorted(glob.glob(os.path.join(WORK, "e2e_hourly", "struct_*.npz"))):
    rep = int(os.path.basename(f_)[7:10])
    for truth_lab, z in [("structural perturbation", dict(np.load(f_))), ("model-consistent", reps[rep])]:
        for name, mu, sd in [("retrieval", "ret_mu", "ret_sd"), ("law", "law_mu", "law_sd")]:
            p = P[name]
            e = z[mu] - z["truth"]
            for lab, s in [("original", z[sd]), ("recalibrated", np.sqrt((p["k"] * z[sd]) ** 2 + p["s_cal"] ** 2))]:
                srows.append({"rep": rep, "cohort": "calibration seeds (0-24)" if rep < 25 else "held out (25-49)",
                              "truth": truth_lab, "estimate": name, "intervals": lab, "MBE": float(e.mean()),
                              **{f"cov{int(100 * lv)}": float(np.mean(np.abs(e) <= norm.ppf(0.5 + lv / 2) * s)) for lv in LEVELS}})
if srows:
    sr_ = pd.DataFrame(srows)
    ids_ = sr_.groupby("cohort")["rep"].agg(lambda x: f"{x.min()}-{x.max()}").to_dict()
    st_cov = sr_.groupby(["cohort", "truth", "estimate", "intervals"]).mean(numeric_only=True).drop(columns="rep").reset_index()
    st_cov["rep_ids"] = st_cov["cohort"].map(ids_)
    st_cov["n_reps"] = st_cov["cohort"].map(sr_.groupby("cohort")["rep"].nunique())
    st_cov.to_csv(os.path.join(WORK, "recal_struct.csv"), index=False)
    print(st_cov.round(3).to_string())
lev_tab = pd.DataFrame(lev_rows)
lev_tab.to_csv(os.path.join(WORK, "recal_levels.csv"), index=False)
print(lev_tab.round(3).to_string())
st_tab = pd.DataFrame(strata_rows)
if FORCING:
    st_tab.to_csv(os.path.join(WORK, "recal_strata.csv"), index=False)
print(ev_tab.round(4).to_string())
print(st_tab.round(4).to_string())

# ---------------- real hold-out year against the three references ----------------
if not os.path.exists(os.path.join(WORK, "hourly_eval_fwd.pkl")):
    print("station-derived files not available: strata by wind and the real hold-out section were skipped")
    sys.exit(0)
ev = pd.read_pickle(os.path.join(WORK, "hourly_eval_fwd.pkl"))
ev = ev[ev["sel"]].copy()
hr = pd.read_pickle(os.path.join(WORK, "hourly.pkl"))
L = SIGMA * (hr.loc[ev.index, "Ta"].values + 273.15) ** 4
R = np.load(os.path.join(WORK, "retrieval_hourly_fwd.npz"))
law_sd = pd.Series(R["E0"].std(0), index=pd.DatetimeIndex(R["hours"])).reindex(ev.index).values
m2 = pd.read_csv(os.path.join(WORK, "merra2_site.csv"))          # existence check only
import xarray as xr                                              # noqa: E402
mfiles = sorted(glob.glob(os.path.join(WORK, "merra2", "m2rad_*.nc4")))
lw = xr.concat([xr.open_dataset(f)[["LWGAB", "EMIS"]].sel(lat=20.0, lon=100.0, method="nearest").load() for f in mfiles], "time")
m2s = (lw["LWGAB"] / lw["EMIS"]).to_series()
m2s.index = m2s.index + pd.Timedelta(minutes=30)
refs = {"ERA5": ev["ref"].values, "CERES": aligned("site")["lw"].reindex(ev.index).values / L,
        "MERRA-2": m2s.reindex(ev.index).values / L}
rr = []
for name, mu, sd in [("retrieval", ev["ret"].values, ev["ret_sd"].values), ("law", ev["law"].values, law_sd)]:
    p = P[name]
    s1 = np.sqrt((p["k"] * sd) ** 2 + p["s_cal"] ** 2)
    for refn, ref in refs.items():
        ok = np.isfinite(ref)
        for lab, s in [("original", sd), ("recalibrated", s1)]:
            for rerr in (0.0, 0.025):
                st = np.sqrt(s[ok] ** 2 + rerr ** 2)
                d_ = np.abs(mu[ok] - ref[ok])
                rr.append({"estimate": name, "reference": refn, "intervals": lab, "reference_error": rerr,
                           **{f"cov{int(100 * lv)}": float(np.mean(d_ <= norm.ppf(0.5 + lv / 2) * st)) for lv in LEVELS}})
real = pd.DataFrame(rr)
real.to_csv(os.path.join(WORK, "recal_real.csv"), index=False)
print(real.round(3).to_string())
