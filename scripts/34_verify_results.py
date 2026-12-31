"""Check the result files of the repository against the more basic outputs stored beside them. No station data are needed.

Recomputed here: posterior summaries, correlations and contraction from the posterior draws; regime means from the daily regime
table; parameter-recovery scores from the per-replicate outputs; the interval recalibration (25_uncertainty_recalibration.py, run in
a temporary copy) and its precipitable-water and sky strata from the hourly synthetic series. The synthetic series, the posterior
draws and the per-replicate scores themselves are not regenerated: their simulation and fits need the station forcing.
The identification-limit tables (script 40, Tables 11 and S31–S35) are rebuilt from the per-run and per-cell outputs, with their definitions,
nesting and H1/H2/H5 decisions; the constrained searches themselves need the station series. Every file named in results_manifest.csv is also checked for existence. Output: verification_report.csv (repository root)."""
import glob
import json
import os
import shutil
import subprocess
import sys
import tempfile

import numpy as np
import pandas as pd
from scipy import stats
from scipy.stats import norm

from common import ROOT, TAB, WORK

W = lambda n: os.path.join(WORK, n)
S = json.load(open(os.path.join(TAB, "summary.json")))
REP = []


def check(item, what, new, old, tol):
    new, old = np.asarray(new, float), np.asarray(old, float)
    d = float(np.nanmax(np.abs(new - old))) if new.shape == old.shape else np.inf
    ok = d <= tol and bool((np.isnan(new) == np.isnan(old)).all())
    REP.append({"item": item, "check": what, "values": int(old.size), "max_abs_difference": d, "tolerance": tol, "result": "pass" if ok else "FAIL"})


def hpdi(x, prob=0.9):
    x = np.sort(x)
    n = int(prob * len(x))
    i = int(np.argmin(x[n:] - x[:len(x) - n]))
    return x[i], x[i + n]


def draws(fn):
    z = dict(np.load(W(fn)))
    return {(k if v.ndim == 1 else f"{k}[{i}]"): (v if v.ndim == 1 else v[:, i]) for k, v in z.items()
            for i in range(1 if v.ndim == 1 else v.shape[1])}


# posterior summaries
for tag, item in (("fwd", "Table 3; Table S7 (a_r, b_r)"), ("rev", "Table 3"), ("fwd_fluxlik", "Table S5 (heat-balance fit)"),
                  ("fwd_ar1", "Table S5 (AR(1) fit)"), ("fwd_wideprior", "Table S5 (wide priors)")):
    z, t = draws(f"posterior_{tag}.npz"), pd.read_csv(W(f"posterior_{tag}.csv")).set_index("param")
    new = [[z[k].mean(), z[k].std(ddof=1), *hpdi(z[k])] for k in t.index]
    check(item, f"posterior mean, SD and 90% highest-density interval from the draws ({tag})", new, t[["mean", "sd", "q05", "q95"]].values, 1e-3)
for sp in ("fwd", "rev"):
    t = pd.read_csv(W(f"posterior_{sp}.csv")).set_index("param")
    check("Tables 3, S7 and S9", f"tables/summary.json equals posterior_{sp}.csv", [[S[f"post_{sp}"][k][c] for c in t.columns] for k in t.index], t.values, 1e-9)
z = draws("posterior_fwd.npz")
pc = pd.read_csv(W("postcorr_fwd.csv"), index_col=0)
nm = lambda k: f"{k[0]}_r[{k[2:]}]" if k[:2] in ("a_", "b_") and k[2:].isdigit() else k
check("Table S37", "posterior correlations from the draws", np.corrcoef([z[nm(k)] for k in pc.columns]), pc.values, 1e-5)
PV = {"eps_m": stats.truncnorm((0.78 - 0.85) / 0.03, (0.92 - 0.85) / 0.03, 0.85, 0.03), "C": stats.norm(0, 0.3),
      "a_h": stats.truncnorm(-14 / 3, np.inf, 14, 3), "b_h": stats.truncnorm(-3.4, np.inf, 6.8, 2), "n_h": stats.truncnorm(-1.5, 2, 0.8, 0.2),
      "p": stats.truncnorm(-2, 5, 1.5, 0.5), "kappa": stats.norm(0, 0.01), "c_m": stats.beta(2, 2), "f_dew": stats.beta(2, 2),
      "delta_s": stats.norm(0.3, 0.3), "mu_a": stats.norm(1.2, 0.5), "mu_b": stats.norm(3, 1)}
idt = pd.read_csv(W("ident_table.csv")).set_index("parameter")
lx = lambda d, k: np.log(d[k]) if k == "C" else d[k]
check("Table 5 (contraction)", "1 - posterior/prior variance (exact prior variance)", [1 - np.var(lx(z, k)) / PV[k].var() for k in idt.index],
      idt["contraction"].values, 0.005)
za, arw = draws("posterior_fwd_ar1.npz"), pd.read_csv(W("ident_ar1_width.csv")).set_index("parameter")
check("Table S39", "posterior means, SDs and their ratio", [[z[k].mean(), lx(z, k).std(), za[k].mean(), lx(za, k).std(), lx(za, k).std() / lx(z, k).std()]
      for k in arw.index], arw[["mean_adopted", "sd_adopted", "mean_ar1", "sd_ar1", "sd_ratio"]].values, 1e-4)
alt = pd.read_csv(W("ident_altprior.csv"))
new = []
for fn in ("posterior_fwd", "posterior_fwd_wideprior", "posterior_fwd_fluxlik", "posterior_fwd_ar1"):
    p = dict(np.load(W(fn + ".npz")))
    new.append([p["a_h"].mean(), p["b_h"].mean(), p["C"].mean(), p["delta_s"].mean(),
                1 - 5 * np.exp(-np.sqrt(np.clip(p["a_r"].mean(0) + p["b_r"].mean(0) * 4.0, 1e-6, None))).mean()])
check("Table S5 (parameters, clear-sky emissivity at 4 cm)", "from the draws of the four fits", new,
      alt[["a_h", "b_h", "C", "delta_s", "eps_clr_4cm"]].values, 1e-4)

# regimes
dy = pd.read_pickle(W("regimes_daily.pkl"))
g = dy.groupby("regime").agg(n=("tcwv", "size"), u850=("u850", "mean"), tcwv=("tcwv", "mean"), tcc=("tcc", "mean"))
check("Table S7 (days, means)", "regime means from regimes_daily.pkl", g.values,
      [[S["regimes"][str(int(i))][c] for c in g.columns] for i in g.index], 0.0051)

# parameter recovery
rc = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(W("recovery_*_*.csv")))], ignore_index=True).drop_duplicates("rep")
check("Tables 5 and S9 (coverage)", f"{len(rc)} replicates", [rc[k].mean() for k in S["recovery_cov"]], list(S["recovery_cov"].values()), 5.1e-4)
check("Table S9 (bias)", f"{len(rc)} replicates", [rc[k].median() for k in S["recovery_err"]], list(S["recovery_err"].values()), 5.1e-5)

# end-to-end: scores of the law recomputed from the hourly series against the per-replicate scores used by Tables 6, S4, S11, S16 and S38
for var in ("base2", "struct", "fluxlik", "ar1"):
    pr = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(W(f"e2e_{var}_*.csv")))], ignore_index=True).set_index("rep").sort_index()
    new, ret = [], []
    for r in pr.index:
        h = np.load(W(os.path.join("e2e_hourly", f"{var}_{r:03d}.npz")))
        e, ep, er = h["law_mu"] - h["truth"], h["law_mu"] - h["truth_law"], h["ret_mu"] - h["truth"]
        new.append([e.mean(), np.sqrt((e ** 2).mean()), ep.mean(), np.sqrt((ep ** 2).mean()), (h["truth"] - h["truth_law"]).std(), len(e)])
        ret.append([er.mean(), np.sqrt((er ** 2).mean())])
    tb = {"base2": "Tables 6 and S38", "struct": "Table S11", "fluxlik": "Table S4", "ar1": "Table S16"}[var]
    check(tb, f"{var}: law MBE and RMSE per replicate from the hourly series", new,
          pr[["law_MBE", "law_RMSE", "lawpart_MBE", "lawpart_RMSE", "resid_sd", "n_test_hours"]].values, 1e-6)
    check(tb, f"{var}: retrieval MBE and RMSE per replicate (smoother mean; the stored scores use a sampled ensemble)", ret,
          pr[["ret_MBE", "ret_RMSE"]].values, 5e-4)

# interval recalibration, run in a temporary copy without any station-derived file
with tempfile.TemporaryDirectory() as tmp:
    shutil.copytree(os.path.join(ROOT, "scripts"), os.path.join(tmp, "scripts"), ignore=shutil.ignore_patterns("__pycache__"))
    os.makedirs(os.path.join(tmp, "work", "e2e_hourly"))
    shutil.copy2(W("posterior_fwd.npz"), os.path.join(tmp, "work"))
    for f in glob.glob(W(os.path.join("e2e_hourly", "*.npz"))):
        h = np.load(f)
        np.savez(os.path.join(tmp, "work", "e2e_hourly", os.path.basename(f)), **{k: h[k] for k in h.files if k not in ("TaK", "v")})
    r = subprocess.run([sys.executable, "25_uncertainty_recalibration.py"], cwd=os.path.join(tmp, "scripts"), capture_output=True, text=True,
                       env={**os.environ, "M1_ROOT": tmp, "PYTHONIOENCODING": "utf-8"})
    if r.returncode:
        REP.append({"item": "Tables 6, S10 and S11", "check": "25_uncertainty_recalibration.py", "result": "FAIL"})
        print(r.stderr[-1500:])
    else:
        a, b = (json.load(open(os.path.join(d, "recal_params.json"))) for d in (os.path.join(tmp, "work"), WORK))
        check("Section 2.4 (k, s_cal)", "recalibration parameters", [list(a[k].values()) for k in ("retrieval", "law")],
              [list(b[k].values()) for k in ("retrieval", "law")], 1e-9)
        for fn, item in (("recal_eval.csv", "Table 6 (last row)"), ("recal_levels.csv", "Table S10"), ("recal_struct.csv", "Table S11 (recalibrated rows)")):
            a, b = (pd.read_csv(os.path.join(d, fn)) for d in (os.path.join(tmp, "work"), WORK))
            c = b.select_dtypes("number").columns
            same = list(a.columns) == list(b.columns) and a.drop(columns=c).equals(b.drop(columns=c))
            check(item, fn, a[c].values if same else [np.inf], b[c].values, 1e-9)

P, EV = json.load(open(W("recal_params.json"))), range(25, 50)
hh = [np.load(W(os.path.join("e2e_hourly", f"base2_{r:03d}.npz"))) for r in EV]
cat = lambda k: np.concatenate([h[k] for h in hh])
w, N, T = cat("w"), cat("N"), cat("truth")
wt = np.quantile(w, [1 / 3, 2 / 3])
GR = {f"w: low (< {wt[0]:.1f} cm)": w < wt[0], "w: middle": (w >= wt[0]) & (w < wt[1]), f"w: high (>= {wt[1]:.1f} cm)": w >= wt[1],
      "Sky: clear (N < 0.3)": N < 0.3, "Sky: partly cloudy": (N >= 0.3) & (N <= 0.7), "Sky: overcast (N > 0.7)": N > 0.7}
st = pd.read_csv(W("recal_strata.csv")).set_index(["estimate", "stratum"])
new, old = [], []
for est, pre in (("retrieval", "ret"), ("law", "law")):
    e, s0 = cat(pre + "_mu") - T, cat(pre + "_sd")
    s1 = np.sqrt((P[est]["k"] * s0) ** 2 + P[est]["s_cal"] ** 2)
    for gn, m in GR.items():
        new.append([m.sum(), e[m].mean(), np.sqrt((e[m] ** 2).mean())] + [np.mean(np.abs(e[m]) <= norm.ppf(q) * s[m]) for q in (0.75, 0.95) for s in (s0, s1)]
                   + [np.mean(2 * norm.ppf(0.95) * s1[m])])
        old.append(st.loc[(est, gn), ["n", "MBE", "RMSE", "cov50_original", "cov50_recalibrated", "cov90_original", "cov90_recalibrated", "width90_recalibrated"]])
check("Table S42 (precipitable-water and sky strata)", "from the hourly series; wind and conductance strata need the station forcing", new, np.array(old, float), 1e-9)

# identification limits (script 40; Section 3.8, Tables 11 and S31–S35). The searches themselves need the station series; here
# every reported table is rebuilt from the per-run and per-cell outputs, and the definitions and nesting are checked.
IS = json.load(open(W("idlim_summary.json")))
Q50 = IS["Q50"]
TL, VR, VA = pd.read_csv(W("idlim_tolerance.csv")), pd.read_csv(W("idlim_datavolume_runs.csv")), pd.read_csv(W("idlim_datavolume.csv"))
GD, SETS = pd.read_csv(W("idlim_grid.csv")), json.load(open(W("idlim_sets.json")))
check("Table S31", "set width = high - low mean emissivity; relative area = reference q / extreme q (Y1 -> Y2 reference = Q50)",
      np.c_[TL["mean_hi"] - TL["mean_lo"], TL["q_nominal"] / TL["q_hi"], TL["q_nominal"] / TL["q_lo"]],
      TL[["W_eps", "area_lo", "area_hi"]].values, 1e-12)
check("Table S31", "reference cooling potential of the Year 1 -> Year 2 rows equals the posterior median Q50",
      TL.loc[TL["direction"] == "Y1->Y2", "q_nominal"].values, np.full((TL["direction"] == "Y1->Y2").sum(), Q50), 1e-12)
nest = []
for dr, g in TL.groupby("direction"):
    g = g.sort_values("delta_K")
    nest += [np.diff(g["W_eps"]).min() >= -1e-9, np.diff(g["area_hi"]).min() >= -1e-9, np.diff(g["area_lo"]).max() <= 1e-9]
check("Table S31", "nested tolerances give nested ranges (width and area range non-decreasing in delta, both directions)",
      np.array(nest, float), np.ones(len(nest)), 0)
check("Table S31", "H1 decision: width at 0.01 K above 0.02 in both directions (idlim_summary.json)",
      [TL.loc[np.isclose(TL["delta_K"], 0.01), "W_eps"].round(4).tolist() + [float((TL.loc[np.isclose(TL["delta_K"], 0.01), "W_eps"] > 0.02).all())]],
      [[IS["H1"]["W_eps_at_0.01K"][d] for d in TL.loc[np.isclose(TL["delta_K"], 0.01), "direction"]] + [float(IS["H1"]["supported"])]], 1e-12)
rw = np.c_[VR["lik_mean_hi"] - VR["lik_mean_lo"], VR["tol0.05_mean_hi"] - VR["tol0.05_mean_lo"],
           VR["tol0.01_mean_hi"] - VR["tol0.01_mean_lo"], Q50 / VR["lik_q_lo"] - Q50 / VR["lik_q_hi"]]
check("Table S32", f"per-run widths and area range from the per-run bounds ({len(VR)} runs)", rw,
      VR[["W_lik", "W_tol0.05", "W_tol0.01", "area_range_lik"]].values, 1e-12)
agg = []
for _, r in VA.iterrows():
    g = VR[(VR["fraction"] == r["fraction"]) & ((VR["scheme"] == r["scheme"]) | (VR["fraction"] == 1.0))]
    agg.append([len(g), g["n_hours"].median()] + [f(g[c]) for c in ("rmse_min_K", "holdout_rmse_K", "W_lik", "W_tol0.01", "W_tol0.05",
                                                                    "area_range_lik", "lik_rmse_rise_K")
                                                  for f in (np.median, lambda x: np.quantile(x, 0.1), lambda x: np.quantile(x, 0.9))])
check("Table S32", "medians and 10th/90th percentiles over the draws, from idlim_datavolume_runs.csv", agg,
      VA.drop(columns=["scheme", "fraction"]).values, 1e-12)
full = VR[VR["fraction"] == 1.0].iloc[0]
t05 = TL[(TL["direction"] == "Y1->Y2") & np.isclose(TL["delta_K"], 0.05)].iloc[0]
check("Tables S31 and S32", "tolerance-set width (+0.05 K) with all Year 1 nights agrees between the two separate searches",
      [full["W_tol0.05"]], [t05["W_eps"]], 1e-6)
h2 = []
for s in ("random", "stratified"):
    w25 = VA[(VA["scheme"] == s) & (VA["fraction"] == 0.25)].iloc[0]
    h2 += [full["W_lik"] / w25["W_lik_median"], full["W_tol0.05"] / w25["W_tol0.05_median"]]
check("Table S32", "H2 ratios 100%/25% and decision (idlim_summary.json)",
      h2 + [float(h2[0] > 0.5 and h2[2] > 0.5 and h2[1] > 0.8 and h2[3] > 0.8)],
      [IS["H2"][s][k] for s in ("random", "stratified") for k in ("ratio_lik", "ratio_tol0.05")] + [float(IS["H2"]["supported"])], 1e-12)
alo, ahi = Q50 / GD["q_max"], Q50 / GD["q_min"]
check("Tables S33 and S34", "area = Q50 / extreme cooling potential; relative half-range (Amax - Amin)/(Amax + Amin); "
      "largest deviation max(1 - Amin, Amax - 1)",
      np.c_[alo, ahi, ahi - alo, (ahi - alo) / (ahi + alo), np.maximum(1 - alo, ahi - 1), GD["mean_hi"] - GD["mean_lo"]],
      GD[["area_lo", "area_hi", "area_range", "area_half_range_rel", "max_dev_from_median_design", "W_eps"]].values, 1e-12)
acc = lambda x: np.inf if pd.isna(x) else x
bad = 0
for cname, g in GD.groupby("centre"):
    rows = list(g.itertuples())
    for r in rows:
        for o in rows:                                         # o is at least as tight as r in both accuracies -> nested box
            if acc(o.ds_acc_K) <= acc(r.ds_acc_K) and acc(o.hc_acc) <= acc(r.hc_acc):
                bad += int(o.W_eps > r.W_eps + 1e-6 or o.area_range > r.area_range + 1e-6)
check("Tables S33 and S34", f"tighter accuracies give nested sets (width and area range not larger; {len(GD)} cells)", [bad], [0], 0)
pm = GD[GD["centre"] == "posterior mean"]
both, alone = pm[pm["ds_acc_K"].notna() & pm["hc_acc"].notna()], pm[pm["ds_acc_K"].isna() ^ pm["hc_acc"].isna()]
within = both[both["area_half_range_rel"] <= 0.10]
h5 = float(len(alone[alone["area_half_range_rel"] <= 0.10]) == 0 and len(within) > 0 and within["ds_acc_K"].max() <= 0.05 + 1e-9
           and within["hc_acc"].max() <= 0.10 + 1e-9)
check("Table S33", "H5 cells within 10% (both measures) and decision (idlim_summary.json)",
      [len(within), len(both[both["max_dev_from_median_design"] <= 0.10]), h5],
      [len(IS["H5"]["cells_within_10pct"]), len(IS["H5"]["cells_maxdev_within_10pct"]), float(IS["H5"]["supported"])], 0)
unc = pm[pm["ds_acc_K"].isna() & pm["hc_acc"].isna()].iloc[0]
check("Table 11 and Fig. 10d", "identified-set rows of idlim_sets.json equal the unconstrained grid cell and the +0.05 K tolerance row",
      [unc[k] for k in ("mean_lo", "mean_hi", "q_min", "q_max", "area_lo", "area_hi")] + [t05[k] for k in ("q_lo", "q_hi", "area_lo", "area_hi")],
      [SETS["likelihood"][k] for k in ("mean_lo", "mean_hi", "q_min", "q_max", "area_lo", "area_hi")]
      + [SETS["tolerance_0.05"][k] for k in ("q_min", "q_max", "area_lo", "area_hi")], 1e-12)


def h_rows(tag):
    T, G, J = pd.read_csv(W(f"idlim_tolerance{tag}.csv")), pd.read_csv(W(f"idlim_grid{tag}.csv")), json.load(open(W(f"idlim_summary{tag}.json")))
    out = {f"H1 width, delta {r['delta_K']:g} K, {r['direction'].replace('->', ' to ')}": r["W_eps"] for _, r in T.iterrows()}
    for s in ("random", "stratified"):
        out[f"H2 likelihood-width ratio 100%/25%, {s}"] = J["H2"][s]["ratio_lik"]
        out[f"H2 tolerance-width ratio 100%/25%, {s}"] = J["H2"][s]["ratio_tol0.05"]
    for _, r in G.iterrows():
        lab = ("none" if pd.isna(r["ds_acc_K"]) else f"±{r['ds_acc_K']:g} K") + ", " + ("none" if pd.isna(r["hc_acc"]) else f"±{100 * r['hc_acc']:.0f}%")
        out[f"H5 area half-range, {lab}"], out[f"H5 largest area deviation, {lab}"] = r["area_half_range_rel"], r["max_dev_from_median_design"]
    for h in ("H1", "H2", "H5"):
        out[f"{h} supported"] = float(J[h]["supported"])
    return out


CB = pd.read_csv(W("combined_confirmation.csv")).set_index("quantity")
ra, rb = h_rows("_subset"), h_rows("_combined")
check("Table S35", "both columns and their difference rebuilt from the idlim_*_subset and idlim_*_combined outputs",
      [[ra[k], rb[k], rb[k] - ra[k]] for k in CB.index], CB.values, 1e-12)
check("Table S35", "subset run on the adopted files reproduces the full run where both computed the same quantity (tolerance rows)",
      pd.read_csv(W("idlim_tolerance_subset.csv"))["W_eps"].values,
      TL.set_index(["direction", "delta_K"]).loc[list(pd.read_csv(W("idlim_tolerance_subset.csv"))[["direction", "delta_K"]].itertuples(index=False, name=None)), "W_eps"].values, 1e-9)

# manifest
mf =os.path.join(ROOT, "results_manifest.csv")
if os.path.exists(mf):
    M = pd.read_csv(mf, keep_default_na=False)
    miss = [f for c in ("output_files", "source_scripts") for x in M[c] for f in x.split("; ") if f and not glob.glob(os.path.join(ROOT, f))]
    REP.append({"item": "results_manifest.csv", "check": "every named file exists" + (": missing " + ", ".join(miss) if miss else ""),
                "values": len(M), "result": "FAIL" if miss else "pass"})
out = pd.DataFrame(REP)
out.to_csv(os.path.join(ROOT, "verification_report.csv"), index=False)
print(out.to_string())
sys.exit(int((out["result"] != "pass").any()))
