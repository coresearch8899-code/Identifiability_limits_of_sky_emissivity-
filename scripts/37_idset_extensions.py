"""Checks and extensions of the identified sets (second revision); run after script 36.

1. Multi-start bounds. The extremes of the hold-out mean law emissivity over the likelihood set are searched again by SLSQP
   from every sampled member of the set and from the sampled non-members with the smallest profile sum of squares, to show
   whether the bounds of script 36 are local. End points found in any scenario are checked against every other scenario
   and searches are restarted from them where they are more extreme, so that nested scenarios give nested sets; the refined
   ends of the admissible set are written back to profile_summary.json (script 36 values kept as *_script36).
2. Night-block bootstrap threshold. The chi-square threshold of Section 2.8 assumes a correctly specified model with AR(1)
   residuals. As a check, nights of Year 1 are resampled with replacement and the statistic SSR_b(theta_hat) - min SSR_b(theta)
   is computed over the sampled theta (law coefficients kept at their profile fits); its 95th percentile replaces the threshold.
3. Admissible ranges. Bounds when Phi_A is widened in delta_s, eps_m or convection.
4. Value of external information (VEI). Bounds when one or more module parameters are known to a stated accuracy, centred on the
   posterior means (widths, not positions, are interpreted): VEI = 1 - W / W_0 for the median hourly half-width of the
   law-free set, the range of the hold-out mean over the likelihood set and the range of the relative cooling area.
5. Measurement requirements. Hourly sensitivities of the closing emissivity (Eq. (14)) at the posterior means, by central
   differences; the accuracy of each input that alone keeps the emissivity error within tau = 0.02, and within tau/2 when four
   sources share the budget in quadrature. The quasi-steady value (A/G) tau is given for comparison.
Outputs: work/idset_multistart.csv, idset_bootstrap.json, idset_scenarios.csv, measurement_requirements.csv."""
import json
import os
import time

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.stats import qmc

from common import WORK
from idset_core import D1, eps_close, hi, holdout, keys, law, lo, n1, night1, profile, sig_y, th_post

TAU = 0.02
ev, H2, D2, L2, REF = holdout()
q = lambda e: float(np.nanmean(L2 * (1 - e)))
PS = json.load(open(os.path.join(WORK, "profile_summary.json")))
CD = pd.read_csv(os.path.join(WORK, "cooling_design.csv")).set_index("source")["q_mean"]
Q50 = float(CD["law, posterior P50"])
PT = pd.read_csv(os.path.join(WORK, "profile_theta.csv"))
TH = PT[keys].values
SSR = n1 * PT["profile_rmse_K"].values ** 2
SSRMIN = float(SSR.min())
THR_CHI = SSRMIN + PS["delta_ssr_lik"]
P = dict(zip(keys, th_post))
t00 = time.time()


def log(*a):
    print(f"[{time.time() - t00:6.0f} s]", *a, flush=True)


# ---------------------------------------------------------------- scenarios
def scen(name, desc, hc1=(10.0, 40.0), thr=None, **kw):
    l, h = lo.copy(), hi.copy()
    for k, (a, b) in kw.items():
        i = keys.index(k)
        l[i], h[i] = a, b
    return {"name": name, "desc": desc, "lo": l, "hi": h, "hc1": hc1, "thr": THR_CHI if thr is None else thr}


BOXLO, BOXHI = dict(zip(keys, lo)), dict(zip(keys, hi))
near = lambda k, d: (max(BOXLO[k], P[k] - d), min(BOXHI[k], P[k] + d))          # clipped to Phi_A, so E1-E8 lie inside E0
rel = lambda k, x: (max(BOXLO[k], P[k] * (1 - x)), min(BOXHI[k], P[k] * (1 + x)))
SC = [scen("E0", "admissible set as in Section 2.8"),
      scen("E1", "sensor offset known to ±0.1 K", delta_s=near("delta_s", 0.1)),
      scen("E2", "sensor offset known to ±0.05 K", delta_s=near("delta_s", 0.05)),
      scen("E3", "convective coefficient known to ±20%", a_h=rel("a_h", 0.2), b_h=rel("b_h", 0.2), n_h=(P["n_h"], P["n_h"])),
      scen("E4", "convective coefficient known to ±10%", a_h=rel("a_h", 0.1), b_h=rel("b_h", 0.1), n_h=(P["n_h"], P["n_h"])),
      scen("E5", "glass emissivity known to ±0.01", eps_m=near("eps_m", 0.01)),
      scen("E6", "heat capacity known to ±10%", C=rel("C", 0.1)),
      scen("E7", "E2 + E4", delta_s=near("delta_s", 0.05), a_h=rel("a_h", 0.1), b_h=rel("b_h", 0.1), n_h=(P["n_h"], P["n_h"])),
      scen("E8", "E7 + E5 + E6", delta_s=near("delta_s", 0.05), a_h=rel("a_h", 0.1), b_h=rel("b_h", 0.1),
           n_h=(P["n_h"], P["n_h"]), eps_m=near("eps_m", 0.01), C=rel("C", 0.1)),
      scen("W1", "wider sensor offset, −0.5 to 0.8 K", delta_s=(-0.5, 0.8)),
      scen("W2", "wider glass emissivity, 0.80–0.95", eps_m=(0.80, 0.95)),
      scen("W3", "wider convection: a_h 5–25, b_h 2–14, h_c(1 m/s) 8–50", hc1=(8.0, 50.0), a_h=(5.0, 25.0), b_h=(2.0, 14.0))]


def contains(big, small):
    """True if the feasible region of scenario `small` is a subset of that of `big` (box, h_c(1 m/s) range, threshold)."""
    return (np.all(small["lo"] >= big["lo"] - 1e-12) and np.all(small["hi"] <= big["hi"] + 1e-12)
            and small["hc1"][0] >= big["hc1"][0] and small["hc1"][1] <= big["hc1"][1] and small["thr"] <= big["thr"] + 1e-9)


def to_unit(sc, th):
    w = sc["hi"] - sc["lo"]
    return np.where(w > 0, (np.clip(th, sc["lo"], sc["hi"]) - sc["lo"]) / np.where(w > 0, w, 1), 0.0)


def lawfree(sc, nsob=2000):
    """Law-free identified set within the scenario box: corners and Sobol points, as in script 35 (hourly envelope kept)."""
    l, h = sc["lo"], sc["hi"]
    corners = np.array(np.meshgrid(*[[0, 1]] * len(keys))).reshape(len(keys), -1).T
    U = np.r_[corners, qmc.Sobol(len(keys), scramble=True, seed=35).random(2048)[:nsob]]
    T = l + U * (h - l)
    hc = T[:, 1] + T[:, 2]
    T = T[(hc >= sc["hc1"][0]) & (hc <= sc["hc1"][1])]
    E = np.array([eps_close(t, D2)[0] for t in T])
    qs = np.array([q(e) for e in E])
    return {"env_lo": E.min(0), "env_hi": E.max(0), "mean_lo": float(E.mean(1).min()), "mean_hi": float(E.mean(1).max()),
            "q_lo": float(qs.min()), "q_hi": float(qs.max())}


def lik_bounds(sc, thr, U0=None, k=3, nsob=256, seed=37, all_starts=False):
    """Extremes of the hold-out mean law emissivity over {theta in box: SSR(theta) <= thr}, multi-start SLSQP."""
    l, h = sc["lo"], sc["hi"]
    w = h - l
    to_th = lambda u: l + np.clip(u, 0, 1) * w
    cache = {}

    def prof_u(u):
        key = tuple(np.round(np.clip(u, 0, 1), 6))
        if key not in cache:
            cache[key] = profile(to_th(u))
        return cache[key]

    mean_law = lambda u: float(law(prof_u(u)[1], D2).mean())
    hc_ok = lambda t: sc["hc1"][0] <= t[1] + t[2] <= sc["hc1"][1]
    if U0 is None:
        U0 = np.r_[[to_unit(sc, th_post)], qmc.Sobol(len(keys), scramble=True, seed=seed).random(nsob)]
    U0 = np.array([u for u in U0 if hc_ok(to_th(u))])
    S0 = np.array([prof_u(u)[0] for u in U0])
    M0 = np.array([mean_law(u) for u in U0])
    feas = np.where(S0 <= thr)[0]
    if len(feas):
        o = feas[np.argsort(M0[feas])]
        st = {"lo": np.arange(len(U0)), "hi": np.arange(len(U0))} if all_starts else {"lo": o[:k], "hi": o[::-1][:k]}
        best = {"lo": (M0[o[0]], U0[o[0]]), "hi": (M0[o[-1]], U0[o[-1]])}
    else:
        o = np.argsort(S0)[:k]
        st, best = {"lo": o, "hi": o}, {"lo": (np.inf, None), "hi": (-np.inf, None)}
    finals = {"lo": [], "hi": []}
    cons = [{"type": "ineq", "fun": lambda u: (thr - prof_u(u)[0]) / sig_y ** 2},
            {"type": "ineq", "fun": lambda u: to_th(u)[1] + to_th(u)[2] - sc["hc1"][0]},
            {"type": "ineq", "fun": lambda u: sc["hc1"][1] - to_th(u)[1] - to_th(u)[2]}]
    for sgn, nm in [(1, "lo"), (-1, "hi")]:
        for j in st[nm]:
            r = minimize(lambda u: sgn * mean_law(u), U0[j], method="SLSQP", bounds=[(0, 1)] * len(keys), constraints=cons,
                         options={"eps": 1e-3, "maxiter": 60, "ftol": 1e-6})
            u = np.clip(r.x, 0, 1)
            if prof_u(u)[0] <= thr * (1 + 1e-6) and hc_ok(to_th(u)):
                v = mean_law(u)
                finals[nm].append(v)
                if (nm == "lo" and v < best[nm][0]) or (nm == "hi" and v > best[nm][0]):
                    best[nm] = (v, u)
    out = {"n_start_points": int(len(U0)), "n_feasible_points": int(len(feas)), "cands": []}
    for nm in ("lo", "hi"):
        v, u = best[nm]
        out[f"starts_{nm}"] = len(finals[nm])
        out[f"within_0.002_{nm}"] = int(np.sum(np.abs(np.array(finals[nm]) - v) <= 0.002)) if u is not None else 0
        if u is not None:
            out["cands"].append(candidate(to_th(u), prof_u(u)))
    return out


def candidate(th, pr):
    """A feasible end point: module parameters, profile SSR, law coefficients and its hold-out summaries."""
    ssr, psi = pr
    e = law(psi, D2)
    return {"theta": np.array(th, float), "ssr": float(ssr), "psi": psi, "mean": float(e.mean()), "q": q(e),
            **{f"RMSE_{rk}": float(np.sqrt(np.nanmean((e - rv) ** 2))) for rk, rv in REF.items()}}


def feasible(c, sc):
    th = c["theta"]
    return (np.all(th >= sc["lo"] - 1e-9) and np.all(th <= sc["hi"] + 1e-9)
            and sc["hc1"][0] - 1e-9 <= th[1] + th[2] <= sc["hc1"][1] + 1e-9 and c["ssr"] <= sc["thr"] * (1 + 1e-6))


def ends(sc, cands):
    f = [c for c in cands if feasible(c, sc)]
    return min(f, key=lambda c: c["mean"]), max(f, key=lambda c: c["mean"])


# ---------------------------------------------------------------- 1. night-block bootstrap threshold
log("bootstrap: profiles with residuals")
codes, uniq = pd.factorize(night1)
nN = len(uniq)
SN = np.empty((len(TH), nN))
for i, t in enumerate(TH):
    _, _, fun = profile(t, full=True)
    SN[i] = np.bincount(codes, fun ** 2, minlength=nN)
ihat = int(np.argmin(SN.sum(1)))
rng = np.random.default_rng(37)
B = 2000
dstar = np.empty(B)
for b in range(B):
    c = np.bincount(rng.integers(0, nN, nN), minlength=nN)
    sb = SN @ c
    dstar[b] = sb[ihat] - sb.min()
thr_boot = float(np.quantile(dstar, 0.95))
SC.append(scen("B", "night-block bootstrap threshold (admissible set)", thr=SSRMIN + thr_boot))
log(f"bootstrap threshold {thr_boot:.2f} K^2 (chi-square {PS['delta_ssr_lik']:.2f})")

# ---------------------------------------------------------------- 2. bounds: multi-start, scenarios, cross-checks
CANDS = []
log("multi-start bounds on the admissible set")
inl = np.where(SSR <= THR_CHI)[0]
nonm = np.setdiff1d(np.argsort(SSR)[:40], inl)[:20]
idx = np.r_[inl, nonm]
ms = lik_bounds(SC[0], THR_CHI, U0=(TH[idx] - lo) / (hi - lo), all_starts=True)
CANDS += ms["cands"]
LB = {"E0": ms}
for sc in SC[1:]:
    log("scenario", sc["name"], sc["desc"])
    U0 = (TH[np.argsort(SSR)[:60]] - lo) / (hi - lo) if sc["name"] == "B" else None     # B has the box of E0
    LB[sc["name"]] = lik_bounds(sc, sc["thr"], U0=U0, k=4 if sc["name"] == "B" else 3)
    CANDS += LB[sc["name"]]["cands"]
# Every end point found in one scenario is a valid point of every scenario whose feasible region contains it. Where such a
# point is more extreme than a scenario's own search, the search is repeated from it (two rounds), so that the sets nest.
refined = {}
for rnd in range(2):
    changed = False
    for sc in SC:
        own = LB[sc["name"]]["cands"]
        if not own:
            continue
        c_lo, c_hi = ends(sc, CANDS)
        o_lo, o_hi = ends(sc, own + refined.get(sc["name"], []))
        better = [c for c, o in ((c_lo, o_lo), (c_hi, o_hi)) if abs(c["mean"] - o["mean"]) > 1e-5]
        if better:
            changed = True
            log(f"round {rnd + 1}: {sc['name']} restarted from {len(better)} point(s) found in other scenarios")
            rb = lik_bounds(sc, sc["thr"], U0=np.array([to_unit(sc, c["theta"]) for c in better]), all_starts=True)
            refined.setdefault(sc["name"], []).extend(rb["cands"] + better)
            CANDS += rb["cands"]
    if not changed:
        break

rows = []
LF = {sc["name"]: lawfree(sc) for sc in SC if sc["name"] != "B"}
END = {}
for sc in SC:
    c_lo, c_hi = ends(sc, CANDS)
    END[sc["name"]] = (c_lo, c_hi)
    if sc["name"] == "B":
        continue
    # law-free envelope: union over the scenarios whose boxes lie inside this one (they are subsets of it)
    sub = [s2["name"] for s2 in SC if s2["name"] != "B" and contains({**sc, "thr": np.inf}, {**s2, "thr": 0})]
    env_lo = np.min([LF[s]["env_lo"] for s in sub], axis=0)
    env_hi = np.max([LF[s]["env_hi"] for s in sub], axis=0)
    qmin, qmax = min(c_lo["q"], c_hi["q"]), max(c_lo["q"], c_hi["q"])
    rows.append({"scenario": sc["name"], "description": sc["desc"], "lf_half_median": float(np.median((env_hi - env_lo) / 2)),
                 "lf_mean_lo": min(LF[s]["mean_lo"] for s in sub), "lf_mean_hi": max(LF[s]["mean_hi"] for s in sub),
                 "lf_q_lo": min(LF[s]["q_lo"] for s in sub), "lf_q_hi": max(LF[s]["q_hi"] for s in sub),
                 "lik_mean_lo": c_lo["mean"], "lik_mean_hi": c_hi["mean"], "lik_q_lo": qmin, "lik_q_hi": qmax,
                 "area_lo": Q50 / qmax, "area_hi": Q50 / qmin,
                 "own_search_mean_lo": ends(sc, LB[sc["name"]]["cands"])[0]["mean"],
                 "own_search_mean_hi": ends(sc, LB[sc["name"]]["cands"])[1]["mean"],
                 "n_feasible_points": LB[sc["name"]]["n_feasible_points"], "n_start_points": LB[sc["name"]]["n_start_points"],
                 **{f"box_{k}": f"{a:.4g}–{b:.4g}" for k, a, b in zip(keys, sc["lo"], sc["hi"])}})
R = pd.DataFrame(rows)
r0 = R.iloc[0]
R["VEI_lawfree_half"] = 1 - R["lf_half_median"] / r0["lf_half_median"]
R["VEI_lik_mean"] = 1 - (R["lik_mean_hi"] - R["lik_mean_lo"]) / (r0["lik_mean_hi"] - r0["lik_mean_lo"])
R["VEI_area"] = 1 - (R["area_hi"] - R["area_lo"]) / (r0["area_hi"] - r0["area_lo"])
# nesting check on every pair of scenarios
nest = []
for a in SC:
    for b in SC:
        if a is not b and contains(a, b):
            la, ha = END[a["name"]][0]["mean"], END[a["name"]][1]["mean"]
            lb_, hb = END[b["name"]][0]["mean"], END[b["name"]][1]["mean"]
            nest.append({"superset": a["name"], "subset": b["name"], "ok": bool(la <= lb_ + 1e-12 and ha >= hb - 1e-12)})
NEST = pd.DataFrame(nest)
assert NEST["ok"].all(), NEST[~NEST["ok"]]
R.to_csv(os.path.join(WORK, "idset_scenarios.csv"), index=False)
log(R[["scenario", "lf_half_median", "lik_mean_lo", "lik_mean_hi", "own_search_mean_lo", "own_search_mean_hi", "area_lo",
       "area_hi", "VEI_lawfree_half", "VEI_lik_mean", "VEI_area"]].round(4).to_string())
log(f"nesting checked on {len(NEST)} pairs: all nested")

# multi-start summary and the refined ends of the likelihood set
e0lo, e0hi = END["E0"]
ms_rows = []
for nm, c in (("lo", e0lo), ("hi", e0hi)):
    ms_rows.append({"bound": nm, "multistart_mean_law": ends(SC[0], ms["cands"])[0 if nm == "lo" else 1]["mean"],
                    "starts": int(len(idx)), "starts_feasible": ms[f"starts_{nm}"], "within_0.002": ms[f"within_0.002_{nm}"],
                    "script36_mean_law": PS["likelihood"].get("opt_law_period_mean_script36", PS["likelihood"]["opt_law_period_mean"])[0 if nm == "lo" else 1],
                    "final_mean_law": c["mean"], "final_q_cool": c["q"], "final_profile_rmse_K": float(np.sqrt(c["ssr"] / n1)),
                    "RMSE_ERA5": c["RMSE_ERA5"], "RMSE_CERES": c["RMSE_CERES"], "RMSE_MERRA-2": c["RMSE_MERRA-2"],
                    **dict(zip(keys, c["theta"]))})
pd.DataFrame(ms_rows).to_csv(os.path.join(WORK, "idset_multistart.csv"), index=False)
log(pd.DataFrame(ms_rows)[["bound", "multistart_mean_law", "within_0.002", "script36_mean_law", "final_mean_law"]].to_string())
# write the refined ends back into profile_summary.json (the values of script 36 are kept under *_script36)
L = PS["likelihood"]
L.setdefault("opt_law_period_mean_script36", L["opt_law_period_mean"])
L.setdefault("opt_q_cool_script36", L["opt_q_cool"])
PS["optimised_bounds"].setdefault("likelihood_script36", PS["optimised_bounds"]["likelihood"])
L["opt_law_period_mean"] = [e0lo["mean"], e0hi["mean"]]
L["opt_q_cool"] = [e0hi["q"], e0lo["q"]]
PS["optimised_bounds"]["likelihood"] = {
    nm: {"law_mean": c["mean"], "q_cool": c["q"], "theta": dict(zip(keys, map(float, c["theta"]))),
         "profile_rmse_K": float(np.sqrt(c["ssr"] / n1)), "hc_1ms": float(c["theta"][1] + c["theta"][2]),
         "eps_clr_4cm": float(np.mean(1 - 5 * np.exp(-np.sqrt(np.clip(c["psi"][0:4] + c["psi"][4:8] * 4.0, 1e-6, None))))),
         "RMSE_ERA5": c["RMSE_ERA5"], "RMSE_CERES": c["RMSE_CERES"], "RMSE_MERRA-2": c["RMSE_MERRA-2"]}
    for nm, c in (("lo", e0lo), ("hi", e0hi))}
PS["refined_by"] = "37_idset_extensions.py (cross-scenario restarts)"
json.dump(PS, open(os.path.join(WORK, "profile_summary.json"), "w"), indent=1)

bl, bh = END["B"]
boot = {"B": B, "n_nights": int(nN), "delta_ssr_chi2": PS["delta_ssr_lik"], "delta_ssr_boot95": thr_boot,
        "delta_ssr_boot_quantiles": {str(p_): float(np.quantile(dstar, p_)) for p_ in (0.5, 0.9, 0.95, 0.99)},
        "rmse_rise_boot95_K": float(np.sqrt((SSRMIN + thr_boot) / n1) - np.sqrt(SSRMIN / n1)),
        "n_sampled_members": int(np.sum(SSR - SSRMIN <= thr_boot)),
        "mean_lo": bl["mean"], "mean_hi": bh["mean"], "q_lo": bh["q"], "q_hi": bl["q"],
        "area_lo": Q50 / bl["q"], "area_hi": Q50 / bh["q"],
        "note": "approximate: law coefficients kept at the profile fits of the original data; minimum over the sampled theta"}
json.dump(boot, open(os.path.join(WORK, "idset_bootstrap.json"), "w"), indent=1, default=float)
log(json.dumps(boot, indent=1, default=float))

# ---------------------------------------------------------------- 5. measurement requirements
log("measurement requirements")
e0, AG = eps_close(th_post, D2)


def dth(i, d, mult=False):
    a, b = th_post.copy(), th_post.copy()
    if mult:
        a[i] *= 1 + d
        b[i] *= 1 - d
    else:
        a[i] += d
        b[i] -= d
    return (eps_close(a, D2)[0] - eps_close(b, D2)[0]) / (2 * d)


def dta(d=0.05):
    Da, Db = dict(D2), dict(D2)
    Da["Ta"], Db["Ta"] = D2["Ta"] + d, D2["Ta"] - d
    return (eps_close(th_post, Da)[0] - eps_close(th_post, Db)[0]) / (2 * d)


def dhc(d=0.01):
    a, b = th_post.copy(), th_post.copy()
    a[[1, 2]] *= 1 + d
    b[[1, 2]] *= 1 - d
    return (eps_close(a, D2)[0] - eps_close(b, D2)[0]) / (2 * d)


S = {"module temperature (K)": dth(4, 0.05), "air temperature (K)": dta(), "glass emissivity (–)": dth(0, 0.005),
     "convective coefficient (%)": dhc() / 100, "heat capacity (%)": dth(6, 0.01, mult=True) / 100,
     "latent fraction f_dew (–)": dth(5, 0.01)}
REQ = pd.DataFrame({k: TAU / np.maximum(np.abs(v), 1e-12) for k, v in S.items()})
REQ["quasi-steady (A/G) tau (K)"] = AG * TAU
IH = pd.read_csv(os.path.join(WORK, "idset_hourly.csv"), parse_dates=["time"]).set_index("time")
cls = IH.reindex(ev.index)
REQ["sky"], REQ["wind"] = cls["sky"].values, cls["wind"].values
mrows = []
for (gname, m) in [("all hours", np.ones(len(REQ), bool))] + \
        [(f"{s}, {w}", (REQ["sky"] == s).values & (REQ["wind"] == w).values)
         for s in ("clear", "partly cloudy", "overcast") for w in ("calm", "moderate", "windy")]:
    sub = REQ[m]
    mrows.append({"group": gname, "n": int(m.sum()), **{k: float(np.median(sub[k])) for k in list(S) + ["quasi-steady (A/G) tau (K)"]},
                  **{f"{k} | shared budget": float(np.median(sub[k])) / 2 for k in list(S)[:4]}})
MR = pd.DataFrame(mrows)
MR.to_csv(os.path.join(WORK, "measurement_requirements.csv"), index=False)
log(MR.round(3).to_string())
log("done")
