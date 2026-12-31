"""Size of the linearisation in the likelihood of Eq. (9) (reviewer analysis).

Eq. (9) uses R/G, the heat-balance residual divided by the conductance G, as the temperature-space error. R/G is the first
Newton step from the observed surface temperature to the temperature T* that closes the balance with the storage term held
at its observed value; G omits the derivative of the latent term. Here T* is found by Newton iteration with the exact
derivative (automatic differentiation) for 200 posterior draws of the Year 1 fit, and the exact departure Ts - T* is
compared with R/G on the training hours.
Output: work/linearisation_check.csv, work/stats_linearisation.json."""
import importlib
import json
import os
import sys

sys.argv = sys.argv[:1] + ["fwd"]
import jax
import jax.numpy as jnp
import numpy as np
import pandas as pd

from common import WORK
import model as M

F = importlib.import_module("05_fit_bayes")
d = F.pack(F.df)
Fs = F.Fs
post = dict(np.load(os.path.join(WORK, "posterior_fwd.npz")))
idx = np.arange(0, len(post["p"]), max(1, len(post["p"]) // 200))[:200]


def residual(Ts, th, eps_sky, C):
    q_rad, q_conv, q_lat, G = M.fluxes(Ts, d["Ta"], d["v"], d["Td"], d["p"], eps_sky, th, Fs)
    return C * 1e3 * d["dTdt"] + q_rad + q_conv - q_lat, G


@jax.jit
def one(eps_m, C, a_h, b_h, n_h, f_dew, delta_s, a_r, b_r, p, kappa, c_m):
    th = dict(eps_m=eps_m, a_h=a_h, b_h=b_h, n_h=n_h, f_dew=f_dew)
    eps_sky = M.eps_allsky(d["w"], M.n_eff(d["N"], d["lcc"], c_m), d["dTinv"], a_r[d["regime"]], b_r[d["regime"]], p, kappa)
    Ts = d["Tm"] - delta_s
    R, G = residual(Ts, th, eps_sky, C)
    dR = jax.grad(lambda T: residual(T, th, eps_sky, C)[0].sum())   # the residual is elementwise in T
    T = Ts
    for _ in range(8):                                       # Newton with the exact derivative (latent term included)
        T = T - residual(T, th, eps_sky, C)[0] / dR(T)
    return R / G, Ts - T, G


lin, ex, Gs = [], [], []
for i in idx:
    a, b, g = one(*(post[k][i] for k in ["eps_m", "C", "a_h", "b_h", "n_h", "f_dew", "delta_s", "a_r", "b_r", "p", "kappa", "c_m"]))
    lin.append(np.asarray(a)); ex.append(np.asarray(b)); Gs.append(np.asarray(g))
lin, ex = np.array(lin), np.array(ex)
diff = lin - ex
rel = np.abs(diff) / np.maximum(np.abs(ex), 1e-3)
N = np.asarray(d["N"])
sigma_y = float(np.mean(post["sigma_y"]))
rows = []
for nm, m in [("all hours", np.ones_like(N, bool)), ("clear (N < 0.3)", N < 0.3), ("overcast (N > 0.7)", N > 0.7)]:
    rows.append({"stratum": nm, "n_hours": int(m.sum()), "rms_exact_K": float(np.sqrt(np.mean(ex[:, m] ** 2))),
                 "rms_linear_K": float(np.sqrt(np.mean(lin[:, m] ** 2))), "rms_difference_K": float(np.sqrt(np.mean(diff[:, m] ** 2))),
                 "p99_abs_difference_K": float(np.percentile(np.abs(diff[:, m]), 99)),
                 "median_relative_difference": float(np.median(rel[:, m])),
                 "slope_linear_on_exact": float(np.polyfit(ex[:, m].ravel(), lin[:, m].ravel(), 1)[0])})
tab = pd.DataFrame(rows)
tab.to_csv(os.path.join(WORK, "linearisation_check.csv"), index=False)
json.dump({"n_draws": int(len(idx)), "sigma_y_mean_K": sigma_y,
           "rms_difference_over_sigma_y": float(np.sqrt(np.mean(diff ** 2)) / sigma_y)},
          open(os.path.join(WORK, "stats_linearisation.json"), "w"), indent=1)
print(tab.round(4).to_string())
print("sigma_y", round(sigma_y, 3), "rms diff / sigma_y", round(float(np.sqrt(np.mean(diff ** 2)) / sigma_y), 4))
