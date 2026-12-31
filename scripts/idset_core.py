"""Shared pieces of scripts 36 and 37: Year 1 and hold-out data, admissible box Phi_A, closing emissivity (Eq. (14)),
emissivity law (Eqs. (5)-(6)), profile fit of the law coefficients and the references on the hold-out hours."""
import glob
import json
import os

import numpy as np
import pandas as pd
import xarray as xr
from scipy.optimize import least_squares

from ceres import aligned
from common import SIGMA, WORK
import model as M

hr = pd.read_pickle(os.path.join(WORK, "hourly.pkl"))
pre = json.load(open(os.path.join(WORK, "stats_preprocess.json")))
Fs = (1 + np.cos(np.radians(float(os.environ.get("TILT_DEG", pre["tilt_fit"]))))) / 2   # TILT_DEG: sensitivity runs only (as in 05)
lt = hr.index + pd.Timedelta(hours=7)
use = hr["use"].values & hr["regime"].notna().values
Y1 = use & (lt >= "2024-09-01") & (lt < "2025-09-01")
post = dict(np.load(os.path.join(WORK, "posterior_fwd.npz")))
sig_y = float(np.mean(post["sigma_y"]))
EPS_B = M.EPS_B
BOX = {"eps_m": (0.84, 0.91), "a_h": (8.0, 20.0), "b_h": (2.8, 10.8), "n_h": (0.5, 1.2), "delta_s": (-0.3, 0.5),
       "f_dew": (0.0, 1.0), "C": (1.5, 20.0)}
keys = list(BOX)
lo, hi = np.array([BOX[k][0] for k in keys]), np.array([BOX[k][1] for k in keys])
th_post = np.array([float(np.mean(post[k])) for k in keys])


def arrays(H):
    return {c: H[c].values for c in ["Tm", "Ta", "v", "Td", "p", "dTdt", "tcwv", "tcc", "lcc", "dTinv"]} | \
        {"reg": H["regime"].values.astype(int)}


def eps_close(th, D):
    """Closing emissivity of Eq. (14) and the weight A/G that converts emissivity into module temperature."""
    eps_m, a_h, b_h, n_h, ds, fd, C = th
    Ts_c = D["Tm"] - ds
    Ts, TaK = Ts_c + 273.15, D["Ta"] + 273.15
    q0 = eps_m * SIGMA * (Fs * Ts ** 4 + (1 - Fs) * (Ts ** 4 - TaK ** 4)) + EPS_B * SIGMA * (Ts ** 4 - TaK ** 4)
    hc = a_h + b_h * np.clip(D["v"], 1e-3, None) ** n_h
    qc = hc * (Ts - TaK)
    rho_a = D["p"] * 100.0 / (M.RD * TaK)
    hm = hc / (rho_a * M.CP * M.LE ** (2.0 / 3.0))
    es = lambda t: 6.1094 * np.exp(17.625 * t / (t + 243.04))
    drho = es(D["Td"]) * 100.0 / (M.RV * TaK) - es(Ts_c) * 100.0 / (M.RV * Ts)
    ql = fd * M.LV * hm * 2e-5 * np.logaddexp(0.0, drho / 2e-5)
    A = eps_m * SIGMA * Fs * TaK ** 4
    G = 4.0 * (eps_m + EPS_B) * SIGMA * Ts ** 3 + hc
    return (C * 1e3 * D["dTdt"] + q0 + qc - ql) / A, A / G


def law(psi, D):
    a, b, p, kappa, c_m = psi[0:4][D["reg"]], psi[4:8][D["reg"]], psi[8], psi[9], psi[10]
    lcc = np.minimum(D["lcc"], D["tcc"])
    N = lcc + c_m * (D["tcc"] - lcc)
    Np = np.clip(N, 1e-6, 1.0) ** p
    w = D["tcwv"]
    clr = 1.0 - (1.0 + w) * np.exp(-np.sqrt(np.clip(a + b * w, 1e-6, None)))
    return clr * (1 - Np) + Np * (1 + kappa * D["dTinv"])


D1 = arrays(hr[Y1])
n1 = int(Y1.sum())
psi0 = np.r_[post["a_r"].mean(0), post["b_r"].mean(0), post["p"].mean(), post["kappa"].mean(), post["c_m"].mean()]
PLO = np.r_[[-3.0] * 4, [0.5] * 4, 0.3, -0.1, 0.0]
PHI = np.r_[[5.0] * 4, [8.0] * 4, 4.0, 0.1, 1.0]
night1 = (lt[Y1] - pd.Timedelta(hours=12)).normalize()


def profile(th, full=False):
    """Profile fit of the law coefficients on the Year 1 temperature residuals for module parameters th."""
    ec, wgt = eps_close(th, D1)
    f = lambda psi: wgt * (law(psi, D1) - ec)
    r = least_squares(f, np.clip(psi0, PLO + 1e-6, PHI - 1e-6), bounds=(PLO, PHI), method="trf", x_scale="jac", max_nfev=400)
    return (float(np.sum(r.fun ** 2)), r.x, r.fun) if full else (float(np.sum(r.fun ** 2)), r.x)


def lag1():
    """Lag-1 autocorrelation of the Eq. (9) residual at the posterior means, within nights."""
    ec0, w0 = eps_close(th_post, D1)
    r0 = w0 * (law(psi0, D1) - ec0)
    same = np.r_[False, night1[1:] == night1[:-1]]
    return float(np.corrcoef(r0[1:][same[1:]], r0[:-1][same[1:]])[0, 1])


def holdout():
    """Screened hold-out hours (as in scripts 08 and 35), their arrays, sigma Ta^4 and the three references."""
    ev = pd.read_pickle(os.path.join(WORK, "hourly_eval_fwd.pkl"))
    ev = ev[ev["sel"]]
    H2 = hr.loc[ev.index]
    L2 = SIGMA * (H2["Ta"].values + 273.15) ** 4
    m2f = sorted(glob.glob(os.path.join(WORK, "merra2", "m2rad_*.nc4")))
    lw = xr.concat([xr.open_dataset(f)[["LWGAB", "EMIS"]].sel(lat=20.0, lon=100.0, method="nearest").load() for f in m2f], "time")
    m2 = (lw["LWGAB"] / lw["EMIS"]).to_series()
    m2.index = m2.index + pd.Timedelta(minutes=30)
    REF = {"ERA5": ev["ref"].values, "CERES": aligned("site")["lw"].reindex(ev.index).values / L2,
           "MERRA-2": m2.reindex(ev.index).values / L2}
    return ev, H2, arrays(H2), L2, REF
