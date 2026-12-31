"""Identified sets, local identifiability and design implications of the PV-based sky emissivity (revision analyses).

1. Local identifiability (Year 1, posterior means): Jacobian of the temperature residual of Eq. (9) with respect to the
   Stage 1 parameters, each scaled by its prior SD and the residual SD sigma_y; singular value decomposition of the scaled
   Jacobian. A squared singular value below 1 marks a direction in which the prior carries more information than the data
   (computed for independent residuals and with the lag-1 autocorrelation of the residuals discounted).
2. Identified set (hold-out hours): Eq. (1) is linear in eps_sky, so every admissible parameter vector gives one closing
   emissivity per hour. The admissible set Theta_A is the prior 95% range of every module parameter intersected with the
   plausibility rule of Section 2.4 (h_c at 1 m/s 10-40 W m-2 K-1, |delta_s| < 0.5 K); eps_m within the glass range
   0.84-0.91. Bounds are the minimum and maximum over the 2^7 corners and 2,000 Sobol points of Theta_A. Because the module
   parameters are constant in time, bounds on night means, on the period mean and on within-night anomalies are taken over
   parameter vectors, not hour by hour.
3. Reliability index R = tau^2 / (tau^2 + h^2), h the half-width of the hourly identified set, tau = 0.02 (about 9 W m-2):
   classes high (R >= 0.8), conditional (0.4-0.8) and low (< 0.4). Scored (a) on real hold-out hours against ERA5, CERES and
   MERRA-2 and (b) on the synthetic end-to-end replicates (base2, 50) against the known truth; there h is computed in
   closed form from the quasi-steady balance (storage and latent terms neglected), whose agreement with the full set is
   reported on real hours.
4. Radiative-cooling resource (Eq. (13), ideal black surface at air temperature) on the screened hold-out hours: posterior
   P05/P50/P95 of the law, the identified interval over Theta_A, the three references and the best classical benchmark,
   and the area needed for a fixed nocturnal cooling demand relative to the posterior median.
Outputs: work/ident_svd.csv, idset_hourly.csv, idset_summary.json, idset_strata.csv, reliability_real.csv,
reliability_synth.csv, coverage_risk.csv, cooling_design.csv."""
import glob
import json
import os

import jax
import jax.numpy as jnp
import numpy as np
import pandas as pd
import xarray as xr
from scipy.stats import qmc

from ceres import aligned
from common import SIGMA, WORK
import model as M

jax.config.update("jax_enable_x64", True)
hr = pd.read_pickle(os.path.join(WORK, "hourly.pkl"))
pre = json.load(open(os.path.join(WORK, "stats_preprocess.json")))
Fs = (1 + np.cos(np.radians(pre["tilt_fit"]))) / 2
lt = hr.index + pd.Timedelta(hours=7)
use = hr["use"].values & hr["regime"].notna().values
Y1 = use & (lt >= "2024-09-01") & (lt < "2025-09-01")
post = dict(np.load(os.path.join(WORK, "posterior_fwd.npz")))
th0 = {k: float(np.mean(post[k])) for k in ["eps_m", "C", "a_h", "b_h", "n_h", "delta_s", "f_dew", "p", "kappa", "c_m"]}
th0["a_r"], th0["b_r"] = post["a_r"].mean(0), post["b_r"].mean(0)
sig_y = float(np.mean(post["sigma_y"]))
out = {}

# ---------------- 1. local identifiability: SVD of the prior-scaled Jacobian ----------------
H1 = hr[Y1]
d1 = {k: jnp.asarray(H1[c].values) for k, c in [("Tm", "Tm"), ("Ta", "Ta"), ("v", "v"), ("Td", "Td"), ("p", "p"),
                                                 ("dTdt", "dTdt"), ("w", "tcwv"), ("N", "tcc"), ("lcc", "lcc"), ("dTinv", "dTinv")]}
reg1 = jnp.asarray(H1["regime"].values.astype(int))
NAMES = ["eps_m", "log_C", "a_h", "b_h", "n_h", "p", "kappa", "c_m", "f_dew", "delta_s", "mu_a", "mu_b"]
SD = np.array([0.03, 0.3, 3.0, 2.0, 0.2, 0.5, 0.01, 0.2236, 0.2236, 0.3, 0.5, 1.0])
x0 = jnp.array([th0["eps_m"], np.log(th0["C"]), th0["a_h"], th0["b_h"], th0["n_h"], th0["p"], th0["kappa"], th0["c_m"],
                th0["f_dew"], th0["delta_s"], 0.0, 0.0])


def resid(x):
    th = dict(eps_m=x[0], a_h=x[2], b_h=x[3], n_h=x[4], f_dew=x[8])
    a = jnp.asarray(th0["a_r"])[reg1] + x[10]
    b = jnp.asarray(th0["b_r"])[reg1] + x[11]
    eps = M.eps_allsky(d1["w"], M.n_eff(d1["N"], d1["lcc"], x[7]), d1["dTinv"], a, b, x[5], x[6])
    Ts = d1["Tm"] - x[9]
    q_rad, q_conv, q_lat, G = M.fluxes(Ts, d1["Ta"], d1["v"], d1["Td"], d1["p"], eps, th, Fs)
    return (jnp.exp(x[1]) * 1e3 * d1["dTdt"] + q_rad + q_conv - q_lat) / G


J = np.asarray(jax.jacfwd(resid)(x0)) * SD[None, :] / sig_y
night = (lt[Y1] - pd.Timedelta(hours=12)).normalize()
r0 = np.asarray(resid(x0))
same = np.r_[False, night[1:] == night[:-1]]
rho = float(np.corrcoef(r0[1:][same[1:]], r0[:-1][same[1:]])[0, 1])
U, s, Vt = np.linalg.svd(J, full_matrices=False)
neff = (1 - rho) / (1 + rho)
rows = []
for k in range(len(s)):
    load = Vt[k] / np.max(np.abs(Vt[k]))
    top = [NAMES[j] for j in np.argsort(-np.abs(Vt[k]))[:4]]
    rows.append({"direction": k + 1, "singular_value": s[k], "s2": s[k] ** 2, "s2_ar1_discounted": s[k] ** 2 * neff,
                 "data_over_prior": s[k] ** 2 * neff > 1, "top_loadings": ", ".join(top),
                 **{f"v_{n}": Vt[k][j] for j, n in enumerate(NAMES)}})
svd = pd.DataFrame(rows)
svd.to_csv(os.path.join(WORK, "ident_svd.csv"), index=False)
out["svd"] = {"n_hours": int(Y1.sum()), "lag1": rho, "neff_factor": neff, "cond": float(s[0] / s[-1]),
              "n_prior_dominated": int((s ** 2 * neff < 1).sum()), "s2_min": float(s[-1] ** 2), "s2_max": float(s[0] ** 2)}
print(svd[["direction", "singular_value", "s2_ar1_discounted", "top_loadings"]].round(3).to_string())

# ---------------- 2. identified set on the hold-out hours ----------------
ev = pd.read_pickle(os.path.join(WORK, "hourly_eval_fwd.pkl"))
ev = ev[ev["sel"]]
H = hr.loc[ev.index]
Ta, Tm, v, Td, P, dTdt = (H[c].values for c in ["Ta", "Tm", "v", "Td", "p", "dTdt"])
TaK = Ta + 273.15
L = SIGMA * TaK ** 4
m2f = sorted(glob.glob(os.path.join(WORK, "merra2", "m2rad_*.nc4")))
lw = xr.concat([xr.open_dataset(f)[["LWGAB", "EMIS"]].sel(lat=20.0, lon=100.0, method="nearest").load() for f in m2f], "time")
m2 = (lw["LWGAB"] / lw["EMIS"]).to_series()
m2.index = m2.index + pd.Timedelta(minutes=30)
REF = {"ERA5": ev["ref"].values, "CERES": aligned("site")["lw"].reindex(ev.index).values / L, "MERRA-2": m2.reindex(ev.index).values / L}

BOX = {"eps_m": (0.84, 0.91), "a_h": (8.0, 20.0), "b_h": (2.8, 10.8), "n_h": (0.5, 1.2), "delta_s": (-0.3, 0.5),
       "f_dew": (0.0, 1.0), "C": (1.5, 20.0)}
keys = list(BOX)
lo, hi = np.array([BOX[k][0] for k in keys]), np.array([BOX[k][1] for k in keys])
corners = np.array(np.meshgrid(*[[0, 1]] * len(keys))).reshape(len(keys), -1).T
sob = qmc.Sobol(len(keys), scramble=True, seed=35).random(2048)[:2000]
Uq = np.r_[corners, sob]
TH = lo + Uq * (hi - lo)
hc1 = TH[:, 1] + TH[:, 2]
TH = TH[(hc1 >= 10) & (hc1 <= 40)]
EPS_B = M.EPS_B


def softplus(x):
    return np.logaddexp(0.0, x)


def eps_close(th, Tm=Tm, Ta=Ta, v=v, Td=Td, P=P, dTdt=dTdt):
    """eps_sky that closes Eq. (1) for each hour, numpy version of model.fluxes (vectorised over hours)."""
    eps_m, a_h, b_h, n_h, ds, fd, C = th
    Ts_c = Tm - ds
    Ts, TaK_ = Ts_c + 273.15, Ta + 273.15
    q0 = eps_m * SIGMA * (Fs * Ts ** 4 + (1 - Fs) * (Ts ** 4 - TaK_ ** 4)) + EPS_B * SIGMA * (Ts ** 4 - TaK_ ** 4)
    hc = a_h + b_h * np.clip(v, 1e-3, None) ** n_h
    qc = hc * (Ts - TaK_)
    rho_a = P * 100.0 / (M.RD * TaK_)
    hm = hc / (rho_a * M.CP * M.LE ** (2.0 / 3.0))
    es = lambda t: 6.1094 * np.exp(17.625 * t / (t + 243.04))
    drho = es(Td) * 100.0 / (M.RV * TaK_) - es(Ts_c) * 100.0 / (M.RV * Ts)
    s_ = 2e-5
    ql = fd * M.LV * hm * s_ * softplus(drho / s_)
    return (C * 1e3 * dTdt + q0 + qc - ql) / (eps_m * SIGMA * Fs * TaK_ ** 4)


E = np.array([eps_close(t) for t in TH])          # (n_theta, n_hours)
e_post = eps_close([th0[k] for k in keys])
lo_h, hi_h = E.min(0), E.max(0)
half = (hi_h - lo_h) / 2
nightH = pd.Series((H.index + pd.Timedelta(hours=7) - pd.Timedelta(hours=12)).normalize(), index=H.index)
codes, uniq = pd.factorize(nightH)
cnt = np.bincount(codes)


def night_mean(X):
    return np.stack([np.bincount(codes, x) / cnt for x in np.atleast_2d(X)])


EN = night_mean(E)                                  # night means per theta
anom = E - EN[:, codes]
anom0 = e_post - night_mean(e_post)[0][codes]
anom_dev = np.abs(anom - anom0[None, :]).max(0)
clear, over = H["tcc"].values < 0.3, H["tcc"].values > 0.7
skyc = np.where(clear, "clear", np.where(over, "overcast", "partly cloudy"))
wt = pd.qcut(v, 3, labels=["calm", "moderate", "windy"]).astype(str)
law, ret = ev["law"].values, ev["ret"].values


def inside(x, l, u):
    ok = np.isfinite(x)
    return float(np.mean((x[ok] >= l[ok]) & (x[ok] <= u[ok])))


summ = {"n_hours": int(len(H)), "n_nights": int(len(uniq)), "n_theta": int(len(TH)),
        "half_median": float(np.median(half)), "half_p10": float(np.quantile(half, 0.1)), "half_p90": float(np.quantile(half, 0.9)),
        "half_flux_median_Wm2": float(np.median(half * L)),
        "frac_upper_gt1": float(np.mean(hi_h > 1.0)),
        "period_mean_lo": float(E.mean(1).min()), "period_mean_hi": float(E.mean(1).max()), "period_mean_post": float(e_post.mean()),
        "night_half_median": float(np.median((EN.max(0) - EN.min(0)) / 2)),
        "anom_dev_median": float(np.median(anom_dev)), "anom_dev_p90": float(np.quantile(anom_dev, 0.9)),
        "law_inside": inside(law, lo_h, hi_h), "ret_inside": inside(ret, lo_h, hi_h)}
for nm, ref in REF.items():
    summ[f"{nm}_inside_hourly"] = inside(ref, lo_h, hi_h)
    rn = night_mean(np.where(np.isfinite(ref), ref, np.nan))[0]
    okn = np.isfinite(rn)
    summ[f"{nm}_inside_night"] = float(np.mean((rn[okn] >= EN.min(0)[okn]) & (rn[okn] <= EN.max(0)[okn])))
    summ[f"{nm}_period_mean"] = float(np.nanmean(ref))
    summ[f"{nm}_below_lower_hourly"] = float(np.mean(ref[np.isfinite(ref)] < lo_h[np.isfinite(ref)]))
# which corner gives the lower / upper period-mean bound
summ["theta_period_lo"] = dict(zip(keys, map(float, TH[E.mean(1).argmin()])))
summ["theta_period_hi"] = dict(zip(keys, map(float, TH[E.mean(1).argmax()])))
srows = []
for sc in ["clear", "partly cloudy", "overcast"]:
    for w in ["calm", "moderate", "windy"]:
        m = (skyc == sc) & (wt == w)
        if m.sum() < 20:
            continue
        srows.append({"sky": sc, "wind": w, "n": int(m.sum()), "half_median": float(np.median(half[m])),
                      "depression_median_K": float(np.median(Ta[m] - Tm[m])), "anom_dev_median": float(np.median(anom_dev[m])),
                      **{f"{nm}_inside": inside(REF[nm][m], lo_h[m], hi_h[m]) for nm in REF}})
strata = pd.DataFrame(srows)
strata.to_csv(os.path.join(WORK, "idset_strata.csv"), index=False)
print(strata.round(3).to_string())

# closed-form quasi-steady half-width (storage and latent neglected), checked against the full set
def qs_eps(Ts_K, TaK_, v_, th):
    eps_m, a_h, b_h, n_h = th[0], th[1], th[2], th[3]
    hc = a_h + b_h * np.clip(v_, 1e-3, None) ** n_h
    return 1 - ((eps_m + EPS_B) * SIGMA * (TaK_ ** 4 - Ts_K ** 4) + hc * (TaK_ - Ts_K)) / (eps_m * SIGMA * Fs * TaK_ ** 4)


CORN = lo + corners * (hi - lo)
CORN = CORN[((CORN[:, 1] + CORN[:, 2]) >= 10) & ((CORN[:, 1] + CORN[:, 2]) <= 40)]


def qs_half(Tm_K, TaK_, v_):
    Eq = np.array([qs_eps(Tm_K - c[4], TaK_, v_, c) for c in CORN])
    return (Eq.max(0) - Eq.min(0)) / 2


half_qs = qs_half(Tm + 273.15, TaK, v)
summ["qs_vs_full_r"] = float(np.corrcoef(half_qs, half)[0, 1])
summ["qs_vs_full_ratio_median"] = float(np.median(half_qs / half))
pd.DataFrame({"time": H.index, "lower": lo_h, "upper": hi_h, "half": half, "half_qs": half_qs, "post_close": e_post,
              "law": law, "ret": ret, **{nm: REF[nm] for nm in REF}, "sky": skyc, "wind": wt,
              "depression": Ta - Tm}).to_csv(os.path.join(WORK, "idset_hourly.csv"), index=False)

# ---------------- 3. reliability index ----------------
# radiative-convective half-width h: corners of (eps_m, a_h, b_h, n_h, delta_s) with f_dew and C at their posterior means
# (both are small: f_dew stays below 0.05 in the likelihood set of script 36); the same quantity is computed in closed form
# for the synthetic replicates
RC = []
for c in np.array(np.meshgrid(*[[0, 1]] * 5)).reshape(5, -1).T:
    t = np.array([th0[k] for k in keys], dtype=float)
    t[[0, 1, 2, 3, 4]] = lo[[0, 1, 2, 3, 4]] + c * (hi[[0, 1, 2, 3, 4]] - lo[[0, 1, 2, 3, 4]])
    if 10 <= t[1] + t[2] <= 40:
        RC.append(eps_close(t))
RC = np.array(RC)
half_rc = (RC.max(0) - RC.min(0)) / 2
summ["half_rc_median"] = float(np.median(half_rc))
summ["half_rc_p10_p90"] = [float(np.quantile(half_rc, 0.1)), float(np.quantile(half_rc, 0.9))]
summ["qs_vs_rc_r"] = float(np.corrcoef(half_qs, half_rc)[0, 1])
summ["qs_vs_rc_ratio_median"] = float(np.median(half_qs / half_rc))
half = half_rc
TAU = 0.02
R = TAU ** 2 / (TAU ** 2 + half ** 2)
cls = np.where(R >= 0.8, "high", np.where(R >= 0.4, "conditional", "low"))
rrows = []
for c in ["high", "conditional", "low"]:
    m = cls == c
    row = {"class": c, "share": float(m.mean()), "half_median": float(np.median(half[m])) if m.any() else np.nan}
    for nm, ref in REF.items():
        ok = m & np.isfinite(ref)
        row[f"law_RMSE_{nm}"] = float(np.sqrt(np.mean((law[ok] - ref[ok]) ** 2)))
        row[f"ret_RMSE_{nm}"] = float(np.sqrt(np.mean((ret[ok] - ref[ok]) ** 2)))
    row["clear_share"] = float(np.mean(clear[m]))
    row["calm_share"] = float(np.mean(wt[m] == "calm"))
    rrows.append(row)
rel = pd.DataFrame(rrows)
rel.to_csv(os.path.join(WORK, "reliability_real.csv"), index=False)
print(rel.round(3).to_string())

# synthetic: truth parameters are the Year 1 posterior means (as in the end-to-end test)
th_true = [th0["eps_m"], th0["a_h"], th0["b_h"], th0["n_h"]]


def ts_from_eps(eps, TaK_, v_):
    """Quasi-steady module surface temperature that closes the balance for a given sky emissivity (Newton)."""
    Ts = TaK_ - 2.0
    hc = th_true[1] + th_true[2] * np.clip(v_, 1e-3, None) ** th_true[3]
    for _ in range(30):
        f = (th_true[0] + EPS_B) * SIGMA * (Ts ** 4 - TaK_ ** 4) + th_true[0] * SIGMA * Fs * TaK_ ** 4 * (1 - eps) + hc * (Ts - TaK_)
        df = 4 * (th_true[0] + EPS_B) * SIGMA * Ts ** 3 + hc
        Ts = Ts - f / df
    return Ts


files = sorted(glob.glob(os.path.join(WORK, "e2e_hourly", "base2_*.npz")))
ERR, HALF, REP = [], [], []
for i, f in enumerate(files):
    z = np.load(f)
    Ts = ts_from_eps(z["truth"], z["TaK"], z["v"])
    Tm_K = Ts + th0["delta_s"]
    ERR.append(z["ret_mu"] - z["truth"])
    HALF.append(qs_half(Tm_K, z["TaK"], z["v"]))
    REP.append(np.full(len(z["truth"]), i))
ERR, HALF, REP = map(np.concatenate, (ERR, HALF, REP))
Rs = TAU ** 2 / (TAU ** 2 + HALF ** 2)
cs = np.where(Rs >= 0.8, "high", np.where(Rs >= 0.4, "conditional", "low"))
syn = []
for c in ["high", "conditional", "low"]:
    m = cs == c
    syn.append({"class": c, "share": float(m.mean()), "half_median": float(np.median(HALF[m])) if m.any() else np.nan,
                "RMSE": float(np.sqrt(np.mean(ERR[m] ** 2))) if m.any() else np.nan,
                "MBE": float(np.mean(ERR[m])) if m.any() else np.nan,
                "P90_abs_err": float(np.quantile(np.abs(ERR[m]), 0.9)) if m.any() else np.nan})
syn = pd.DataFrame(syn)
syn.to_csv(os.path.join(WORK, "reliability_synth.csv"), index=False)
print(syn.round(4).to_string())
summ["synth_n_rep"] = len(files)
summ["synth_r_abs_err_half"] = float(np.corrcoef(np.abs(ERR), HALF)[0, 1])
# replicate-wise: does the error scale with h within replicates?
rr = [np.corrcoef(np.abs(ERR[REP == i]), HALF[REP == i])[0, 1] for i in range(len(files))]
summ["synth_r_within_rep_median"] = float(np.median(rr))
crow = []
order_s, order_r = np.argsort(HALF), np.argsort(half)
for frac in np.arange(0.1, 1.0001, 0.1):
    ks, kr = order_s[: int(round(frac * len(order_s)))], order_r[: int(round(frac * len(order_r)))]
    row = {"retained": round(float(frac), 1), "synth_RMSE": float(np.sqrt(np.mean(ERR[ks] ** 2))),
           "half_max_synth": float(HALF[ks].max())}
    for nm, ref in REF.items():
        ok = np.isfinite(ref[kr])
        row[f"law_RMSE_{nm}"] = float(np.sqrt(np.mean((law[kr][ok] - ref[kr][ok]) ** 2)))
        row[f"ret_RMSE_{nm}"] = float(np.sqrt(np.mean((ret[kr][ok] - ref[kr][ok]) ** 2)))
    crow.append(row)
cr = pd.DataFrame(crow)
cr.to_csv(os.path.join(WORK, "coverage_risk.csv"), index=False)
print(cr.round(4).to_string())

# ---------------- 4. radiative-cooling resource and design area ----------------
def q_mean(eps):
    return float(np.nanmean(L * (1 - eps)))


reg = H["regime"].values.astype(int)
draws = range(0, len(post["p"]), 40)
qlaw = np.array([q_mean(np.asarray(M.eps_allsky(jnp.asarray(H["tcwv"].values), M.n_eff(jnp.asarray(H["tcc"].values),
                 jnp.asarray(H["lcc"].values), post["c_m"][i]), jnp.asarray(H["dTinv"].values), post["a_r"][i][reg],
                 post["b_r"][i][reg], post["p"][i], post["kappa"][i]))) for i in draws])
qset = np.array([q_mean(e) for e in E])
q50 = float(np.median(qlaw))
crows = [{"source": "law, posterior P05", "q_mean": float(np.quantile(qlaw, 0.05))},
         {"source": "law, posterior P50", "q_mean": q50},
         {"source": "law, posterior P95", "q_mean": float(np.quantile(qlaw, 0.95))},
         {"source": "identified set, lower", "q_mean": float(qset.min())},
         {"source": "identified set, upper", "q_mean": float(qset.max())},
         {"source": "closing at posterior means", "q_mean": q_mean(e_post)},
         {"source": "best classical + CD", "q_mean": q_mean(ev["best"].values)}]
crows += [{"source": nm, "q_mean": q_mean(ref)} for nm, ref in REF.items()]
cd = pd.DataFrame(crows)
cd["area_rel_P50"] = q50 / cd["q_mean"]
cd["hours"] = len(H)
cd.to_csv(os.path.join(WORK, "cooling_design.csv"), index=False)
print(cd.round(3).to_string())
summ["cooling"] = cd.set_index("source")["q_mean"].to_dict()
out["idset"] = summ
json.dump(out, open(os.path.join(WORK, "idset_summary.json"), "w"), indent=1, default=float)
print(json.dumps(out, indent=1, default=float))
