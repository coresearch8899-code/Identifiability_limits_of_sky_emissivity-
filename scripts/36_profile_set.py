"""Law-constrained identified set (profile analysis of the module parameters; revision analysis).

Without the emissivity law every admissible module-parameter vector closes Eq. (1) exactly (script 35). With the law, a
module-parameter vector theta is supported by the data only if some set of law coefficients psi reproduces the closing
emissivity in temperature units. For each theta in the admissible set Theta_A (as in script 35) the law coefficients
(a_r, b_r for four regimes, p, kappa, c_m) are fitted on the Year 1 hours by minimising the temperature residual of Eq. (9),
r_t = (A_t / G_t) (eps_law,t - eps_close,t), A_t = eps_m F_s sigma T_a^4; SSR(theta) is the profile sum of squares.
Two sets are formed: a likelihood set, SSR(theta) - SSR_min <= sigma_y^2 chi2_{7,0.95} / n_eff with n_eff the AR(1)
discount of the residuals (the model taken as correct), and a tolerance set, profile RMSE within +0.05 K of the minimum
(allowing for structural error of the size seen between model variants, Table 4). For the members of each set the law is
applied to the hold-out hours, and bounds are taken on the hourly law, on its period mean and on the mean radiative-cooling
potential (Eq. (13)). Parameter-group decomposition of the law-free half-width is also given.
Outputs: work/profile_theta.csv, profile_summary.json, idset_decomposition.csv."""
import json
import os
import time

import numpy as np
import pandas as pd
from scipy.stats import chi2, qmc

from common import WORK
from idset_core import D1, eps_close, hi, holdout, keys, lag1, law, lo, n1, profile, sig_y, th_post

NSOB = int(os.environ.get("NSOB", 3000))

corners = np.array(np.meshgrid(*[[0, 1]] * len(keys))).reshape(len(keys), -1).T
sob = qmc.Sobol(len(keys), scramble=True, seed=36).random(4096)[:NSOB]
TH = np.r_[[th_post], lo + np.r_[corners, sob] * (hi - lo)]
hc1 = TH[:, 1] + TH[:, 2]
TH = TH[(hc1 >= 10) & (hc1 <= 40)]
t0 = time.time()
res = [profile(t) for t in TH]
print(f"{len(TH)} profiles in {time.time() - t0:.0f} s")
SSR = np.array([r[0] for r in res])
PSI = np.array([r[1] for r in res])
rho = lag1()          # lag-1 autocorrelation of the residual at the posterior means (as in script 35)
neff = (1 - rho) / (1 + rho)
rmse = np.sqrt(SSR / n1)
dlik = sig_y ** 2 * chi2.ppf(0.95, 7) / neff
in_lik = SSR - SSR.min() <= dlik
in_tol = rmse - rmse.min() <= 0.05

# hold-out hours
ev, H2, D2, L2, REF = holdout()
LAW2 = np.array([law(p, D2) for p in PSI])
CL2 = np.array([eps_close(t, D2)[0] for t in TH])
q = lambda e: float(np.nanmean(L2 * (1 - e)))
rows = pd.DataFrame(TH, columns=keys)
rows["profile_rmse_K"] = rmse
rows["in_likelihood_set"] = in_lik
rows["in_tolerance_set"] = in_tol
rows["law_mean_Y2"] = LAW2.mean(1)
rows["eps_clr_4cm"] = [float(np.mean(1 - 5 * np.exp(-np.sqrt(np.clip(p[0:4] + p[4:8] * 4.0, 1e-6, None))))) for p in PSI]
rows["q_cool_law"] = [q(e) for e in LAW2]
rows["hc_1ms"] = TH[:, 1] + TH[:, 2]
rows.to_csv(os.path.join(WORK, "profile_theta.csv"), index=False)

out = {"n_theta": int(len(TH)), "n_hours_Y1": n1, "lag1": rho, "neff": neff, "delta_ssr_lik": dlik,
       "rmse_min": float(rmse.min()), "rmse_post": float(rmse[0])}
for tag, m in [("likelihood", in_lik), ("tolerance", in_tol), ("admissible", np.ones(len(TH), bool))]:
    lo_h, hi_h = LAW2[m].min(0), LAW2[m].max(0)
    s = {"n_members": int(m.sum()), "law_period_mean_lo": float(LAW2[m].mean(1).min()),
         "law_period_mean_hi": float(LAW2[m].mean(1).max()), "law_half_median": float(np.median((hi_h - lo_h) / 2)),
         "eps_clr_4cm_lo": float(rows["eps_clr_4cm"][m].min()), "eps_clr_4cm_hi": float(rows["eps_clr_4cm"][m].max()),
         "hc1_lo": float(rows["hc_1ms"][m].min()), "hc1_hi": float(rows["hc_1ms"][m].max()),
         "q_cool_lo": float(rows["q_cool_law"][m].min()), "q_cool_hi": float(rows["q_cool_law"][m].max()),
         "delta_s_lo": float(TH[m, 4].min()), "delta_s_hi": float(TH[m, 4].max()),
         "f_dew_hi": float(TH[m, 5].max())}
    for nm, ref in REF.items():
        ok = np.isfinite(ref)
        s[f"{nm}_inside_hourly"] = float(np.mean((ref[ok] >= lo_h[ok]) & (ref[ok] <= hi_h[ok])))
        s[f"{nm}_mean_inside"] = bool(s["law_period_mean_lo"] <= np.nanmean(ref) <= s["law_period_mean_hi"])
        # agreement of the member laws with the reference: range of RMSE
        rm = np.sqrt(np.nanmean((LAW2[m][:, ok] - ref[ok]) ** 2, axis=1))
        s[f"{nm}_RMSE_range"] = [float(rm.min()), float(rm.max())]
    # anomalies: correlation and amplitude of within-night anomalies relative to the posterior-mean member
    nightH = pd.Series((H2.index + pd.Timedelta(hours=7) - pd.Timedelta(hours=12)).normalize(), index=H2.index)
    codes = pd.factorize(nightH)[0]
    cnt = np.bincount(codes)
    an = lambda e: e - (np.bincount(codes, e) / cnt)[codes]
    a0 = an(CL2[0])
    cors, slopes = [], []
    for e in CL2[m]:
        a = an(e)
        cors.append(np.corrcoef(a, a0)[0, 1])
        slopes.append(np.sum(a * a0) / np.sum(a0 * a0))
    s["closing_anom_corr_min"] = float(np.min(cors))
    s["closing_anom_amp_range"] = [float(np.min(slopes)), float(np.max(slopes))]
    out[tag] = s
# direct bounds: extremes of the hold-out mean law emissivity subject to the profile constraint (SLSQP over the unit box,
# started from every sampled member of the set; the sampled members are a thin cover of a ridge)
from scipy.optimize import minimize

cache = {}


def prof_u(u):
    key = tuple(np.round(u, 6))
    if key not in cache:
        cache[key] = profile(lo + np.clip(u, 0, 1) * (hi - lo))
    return cache[key]


def mean_law(u):
    return float(law(prof_u(u)[1], D2).mean())


opt = {}
for tag, dmax in [("likelihood", dlik), ("tolerance", None)]:
    thr = SSR.min() + dmax if dmax is not None else n1 * (rmse.min() + 0.05) ** 2
    mem = np.where(in_lik if tag == "likelihood" else in_tol)[0]
    starts = mem if len(mem) <= 12 else mem[np.argsort(LAW2[mem].mean(1))[[0, 1, 2, -3, -2, -1]]]
    mm = LAW2[mem].mean(1)
    best = {"lo": (float(mm.min()), (TH[mem[mm.argmin()]] - lo) / (hi - lo)),
            "hi": (float(mm.max()), (TH[mem[mm.argmax()]] - lo) / (hi - lo))}
    for sgn, nm in [(1, "lo"), (-1, "hi")]:
        for j in starts:
            u0 = (TH[j] - lo) / (hi - lo)
            cons = [{"type": "ineq", "fun": lambda u: (thr - prof_u(u)[0]) / sig_y ** 2},
                    {"type": "ineq", "fun": lambda u: (lo[1] + u[1] * (hi[1] - lo[1]) + lo[2] + u[2] * (hi[2] - lo[2])) - 10}]
            r = minimize(lambda u: sgn * mean_law(u), u0, method="SLSQP", bounds=[(0, 1)] * len(keys), constraints=cons,
                         options={"eps": 1e-3, "maxiter": 60, "ftol": 1e-6})
            u = np.clip(r.x, 0, 1)
            if prof_u(u)[0] <= thr * (1 + 1e-6):
                val = mean_law(u)
                if (nm == "lo" and val < best[nm][0]) or (nm == "hi" and val > best[nm][0]):
                    best[nm] = (val, u)
    res_t = {}
    for nm in ("lo", "hi"):
        val, u = best[nm]
        th = lo + u * (hi - lo)
        ps = prof_u(u)[1]
        e = law(ps, D2)
        res_t[nm] = {"law_mean": val, "q_cool": q(e), "theta": dict(zip(keys, map(float, th))),
                     "profile_rmse_K": float(np.sqrt(prof_u(u)[0] / n1)), "hc_1ms": float(th[1] + th[2]),
                     "eps_clr_4cm": float(np.mean(1 - 5 * np.exp(-np.sqrt(np.clip(ps[0:4] + ps[4:8] * 4.0, 1e-6, None))))),
                     **{f"RMSE_{k}": float(np.sqrt(np.nanmean((e - v) ** 2))) for k, v in REF.items()}}
    opt[tag] = res_t
    out[tag]["opt_law_period_mean"] = [res_t["lo"]["law_mean"], res_t["hi"]["law_mean"]]
    out[tag]["opt_q_cool"] = [res_t["hi"]["q_cool"], res_t["lo"]["q_cool"]]
out["optimised_bounds"] = opt
out["posterior_member"] = {"law_mean": float(LAW2[0].mean()), "q_cool": q(LAW2[0])}
print(json.dumps(out, indent=1))
json.dump(out, open(os.path.join(WORK, "profile_summary.json"), "w"), indent=1)

# decomposition of the law-free hourly half-width by parameter group (others at posterior means)
GROUPS = {"convection (a_h, b_h, n_h)": [1, 2, 3], "sensor offset (delta_s)": [4], "glass emissivity (eps_m)": [0],
          "latent (f_dew)": [5], "storage (C)": [6], "all": list(range(7))}
drows = []
for g, idx in GROUPS.items():
    sub = np.array(np.meshgrid(*[[0, 1]] * len(idx))).reshape(len(idx), -1).T
    E = []
    for c in sub:
        t = th_post.copy()
        t[idx] = lo[idx] + c * (hi[idx] - lo[idx])
        if 10 <= t[1] + t[2] <= 40:
            E.append(eps_close(t, D2)[0])
    E = np.array(E)
    h = (E.max(0) - E.min(0)) / 2
    drows.append({"group": g, "half_median": float(np.median(h)), "half_p90": float(np.quantile(h, 0.9)),
                  "period_mean_lo": float(E.mean(1).min()), "period_mean_hi": float(E.mean(1).max())})
dec = pd.DataFrame(drows)
dec.to_csv(os.path.join(WORK, "idset_decomposition.csv"), index=False)
print(dec.round(4).to_string())
