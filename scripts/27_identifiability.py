"""Identifiability and sensitivity of the Stage 1 parameters (reviewer analyses).

1. Prior-to-posterior contraction, 1 - var(posterior)/var(prior), for every parameter of the Year 1 fit (C on the log
   scale), next to its recovery coverage and bias.
2. Sensitivity of the emissivity that closes the energy balance to each module parameter: Eq. (1) is linear in eps_sky,
   so for every hold-out hour eps_sky is solved in closed form with all parameters at their posterior means, and one
   parameter at a time is shifted by +-1 prior SD.
3. Alternative priors: the law of a refit with wide priors on C, a_h and b_h (posterior_fwd_wideprior.npz) is scored
   against ERA5, CERES and MERRA-2 next to the adopted fit.
Outputs: work/ident_table.csv, ident_sensitivity.csv, ident_altprior.csv."""
import glob
import json
import os

import jax
import jax.numpy as jnp
import numpy as np
import numpyro.distributions as dist
import pandas as pd
import xarray as xr

from ceres import aligned
from common import SIGMA, TAB, WORK
import model as M

post = dict(np.load(os.path.join(WORK, "posterior_fwd.npz")))
S = json.load(open(os.path.join(TAB, "summary.json")))
RC, ER = S["recovery_cov"], S["recovery_err"]
key = jax.random.PRNGKey(0)
PRIORS = {"eps_m": dist.TruncatedNormal(0.85, 0.03, low=0.78, high=0.92), "C": dist.Normal(np.log(11.0), 0.3),
          "a_h": dist.TruncatedNormal(14.0, 3.0, low=0.0), "b_h": dist.TruncatedNormal(6.8, 2.0, low=0.0),
          "n_h": dist.TruncatedNormal(0.8, 0.2, low=0.5, high=1.2), "p": dist.TruncatedNormal(1.5, 0.5, low=0.5, high=4.0),
          "kappa": dist.Normal(0.0, 0.01), "c_m": dist.Beta(2.0, 2.0), "f_dew": dist.Beta(2.0, 2.0),
          "delta_s": dist.Normal(0.3, 0.3), "mu_a": dist.Normal(1.2, 0.5), "mu_b": dist.Normal(3.0, 1.0)}
ROLE = {"eps_m": "module (radiative)", "C": "module (storage)", "a_h": "convection", "b_h": "convection", "n_h": "convection",
        "p": "emissivity law", "kappa": "emissivity law", "c_m": "emissivity law", "f_dew": "latent heat (effective)",
        "delta_s": "sensor", "mu_a": "emissivity law (regime intercepts)", "mu_b": "emissivity law (regime slopes)"}
rows = []
for k, pr in PRIORS.items():
    v_prior = float(np.var(np.asarray(pr.sample(key, (200000,)))))
    x = np.log(post[k]) if k == "C" else post[k]
    v_post = float(np.var(x))
    cov_key = {"mu_a": "a_r[0]_in90", "mu_b": "b_r[0]_in90"}.get(k, f"{k}_in90")
    rows.append({"parameter": k, "role": ROLE[k], "posterior_mean": float(np.mean(post[k])), "prior_sd": np.sqrt(v_prior),
                 "posterior_sd": np.sqrt(v_post), "contraction": 1 - v_post / v_prior,
                 "recovery_coverage": RC.get(cov_key, np.nan), "recovery_bias": ER.get(cov_key.replace("_in90", "_err"), np.nan)})
ident = pd.DataFrame(rows)
ident.to_csv(os.path.join(WORK, "ident_table.csv"), index=False)
print(ident.round(3).to_string())

# ---------------- 2. sensitivity of the closing emissivity ----------------
hr = pd.read_pickle(os.path.join(WORK, "hourly.pkl"))
pre = json.load(open(os.path.join(WORK, "stats_preprocess.json")))
Fs = (1 + np.cos(np.radians(pre["tilt_fit"]))) / 2
lt = hr.index + pd.Timedelta(hours=7)
H = hr[(lt >= "2025-09-01") & hr["use"].values & hr["regime"].notna().values]
th0 = {k: float(np.mean(post[k])) for k in ["eps_m", "C", "a_h", "b_h", "n_h", "delta_s", "f_dew"]}


def eps_close(th):
    """eps_sky that closes Eq. (1) hour by hour (Eq. (2) is linear in eps_sky)."""
    Ts = jnp.asarray(H["Tm"].values) - th["delta_s"]
    q0, qc, ql, _ = M.fluxes(Ts, jnp.asarray(H["Ta"].values), jnp.asarray(H["v"].values), jnp.asarray(H["Td"].values),
                             jnp.asarray(H["p"].values), 0.0, th, Fs)
    TaK = H["Ta"].values + 273.15
    num = th["C"] * 1e3 * H["dTdt"].values + np.asarray(q0) + np.asarray(qc) - np.asarray(ql)
    return num / (th["eps_m"] * SIGMA * Fs * TaK ** 4)


e0 = eps_close(th0)
L = SIGMA * (H["Ta"].values + 273.15) ** 4
clear = H["tcc"].values < 0.3
over = H["tcc"].values > 0.7
SHIFT = {"a_h": 3.0, "b_h": 2.0, "n_h": 0.2, "C": None, "eps_m": 0.03, "delta_s": 0.3}
srows = []
for k, d in SHIFT.items():
    for sign in (-1, 1):
        th = dict(th0)
        th[k] = th0[k] * np.exp(sign * 0.3) if k == "C" else th0[k] + sign * d
        de = eps_close(th) - e0
        srows.append({"parameter": k, "shift": ("x exp(" + ("+" if sign > 0 else "-") + "0.3)") if k == "C" else f"{sign * d:+g}",
                      "d_eps_mean": float(np.mean(de)), "d_eps_clear": float(np.mean(de[clear])),
                      "d_eps_overcast": float(np.mean(de[over])), "d_flux_Wm2": float(np.mean(de * L))})
sens = pd.DataFrame(srows)
sens.to_csv(os.path.join(WORK, "ident_sensitivity.csv"), index=False)
print(sens.round(4).to_string())

# ---------------- 3. alternative priors ----------------
ev = pd.read_pickle(os.path.join(WORK, "hourly_eval_fwd.pkl"))
ev = ev[ev["sel"]]
He = hr.loc[ev.index]
Le = SIGMA * (He["Ta"].values + 273.15) ** 4
m2f = sorted(glob.glob(os.path.join(WORK, "merra2", "m2rad_*.nc4")))
lw = xr.concat([xr.open_dataset(f)[["LWGAB", "EMIS"]].sel(lat=20.0, lon=100.0, method="nearest").load() for f in m2f], "time")
m2 = (lw["LWGAB"] / lw["EMIS"]).to_series()
m2.index = m2.index + pd.Timedelta(minutes=30)
refs = {"ERA5": ev["ref"].values, "CERES": aligned("site")["lw"].reindex(ev.index).values / Le, "MERRA-2": m2.reindex(ev.index).values / Le}
arows = []
for tag, fn in [("adopted priors", "posterior_fwd.npz"), ("wide priors on C, a_h, b_h", "posterior_fwd_wideprior.npz"),
                ("heat-balance-space likelihood", "posterior_fwd_fluxlik.npz"), ("AR(1) residuals", "posterior_fwd_ar1.npz")]:
    if not os.path.exists(os.path.join(WORK, fn)):
        continue
    p = dict(np.load(os.path.join(WORK, fn)))
    r = He["regime"].values.astype(int)
    law = np.mean([np.asarray(M.eps_allsky(jnp.asarray(He["tcwv"].values), M.n_eff(jnp.asarray(He["tcc"].values),
                                                                                    jnp.asarray(He["lcc"].values), p["c_m"][i]),
                                           jnp.asarray(He["dTinv"].values), p["a_r"][i][r], p["b_r"][i][r], p["p"][i], p["kappa"][i]))
                   for i in range(0, len(p["p"]), 40)], axis=0)
    row = {"priors": tag, "a_h": float(p["a_h"].mean()), "b_h": float(p["b_h"].mean()), "C": float(p["C"].mean()),
           "h_c_1ms": float(p["a_h"].mean() + p["b_h"].mean()), "delta_s": float(p["delta_s"].mean()),
           "eps_clr_4cm": float(np.mean(1 - 5 * np.exp(-np.sqrt(np.clip(p["a_r"].mean(0) + p["b_r"].mean(0) * 4.0, 1e-6, None)))))}
    for nm, ref in refs.items():
        ok = np.isfinite(ref)
        d = law[ok] - ref[ok]
        row[f"MBE_{nm}"] = float(d.mean())
        row[f"RMSE_{nm}"] = float(np.sqrt(np.mean(d ** 2)))
    arows.append(row)
alt = pd.DataFrame(arows)
alt.to_csv(os.path.join(WORK, "ident_altprior.csv"), index=False)
print(alt.round(3).to_string())

# ---------------- 4. posterior widths with independent and with AR(1) residuals ----------------
if os.path.exists(os.path.join(WORK, "posterior_fwd_ar1.npz")):
    pa = dict(np.load(os.path.join(WORK, "posterior_fwd_ar1.npz")))
    wrows = []
    for k in ["eps_m", "C", "a_h", "b_h", "n_h", "p", "kappa", "c_m", "f_dew", "delta_s", "mu_a", "mu_b"]:
        x0, x1 = (np.log(post[k]), np.log(pa[k])) if k == "C" else (post[k], pa[k])
        wrows.append({"parameter": k, "mean_adopted": float(np.mean(post[k])), "sd_adopted": float(np.std(x0)),
                      "mean_ar1": float(np.mean(pa[k])), "sd_ar1": float(np.std(x1)), "sd_ratio": float(np.std(x1) / np.std(x0))})
    wd = pd.DataFrame(wrows)
    wd.to_csv(os.path.join(WORK, "ident_ar1_width.csv"), index=False)
    json.dump({"phi_mean": float(pa["phi"].mean()), "phi_q05": float(np.quantile(pa["phi"], 0.05)),
               "phi_q95": float(np.quantile(pa["phi"], 0.95))}, open(os.path.join(WORK, "stats_ar1.json"), "w"), indent=1)
    print(wd.round(3).to_string())
