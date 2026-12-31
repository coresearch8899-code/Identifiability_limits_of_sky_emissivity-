"""Stage 2: nonlinear state-space retrieval at 5-min resolution.

State x = [Tm, d_eps]; observation = measured Tm. Extended Kalman filter followed
by a Rauch-Tung-Striebel smoother, run for 200 posterior draws.

usage: py 07_ekf_retrieval.py fwd|rev
"""
import json
import os
import sys
import time

import jax
import jax.numpy as jnp
import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar

from common import WORK
from prep5 import load_segments
import model as M

split = sys.argv[1] if len(sys.argv) > 1 else "fwd"
NDRAW, DT, NSUB = 200, 300.0, 20      # 15-s explicit sub-steps (module time constant ~1 min)
ETA_H = float(os.environ.get("ETA_H", 0.01))          # allowed hourly drift of d_eps
TAG = split + ("" if ETA_H == 0.01 else f"_eta{ETA_H:g}")
P0_DE = 0.04 ** 2

pre = json.load(open(os.path.join(WORK, "stats_preprocess.json")))
Fs = (1 + np.cos(np.radians(pre["tilt_fit"]))) / 2
post = dict(np.load(os.path.join(WORK, f"posterior_{split}.npz")))

S = load_segments()
reset = S["reset"].values
print("5-min nocturnal samples", len(S), "segments", int(reset.sum()))

f = {c: jnp.asarray(S[c].values) for c in ["Ta", "v", "Td", "p"]}
y = jnp.asarray(S["Tm"].values)
w, N, dTinv = jnp.asarray(S["w"].values), jnp.asarray(S["N"].values), jnp.asarray(S["dTinv"].values)
L = jnp.asarray(S["lcc"].values)
reg = jnp.asarray(S["regime"].values.astype(int))
rs = jnp.asarray(S["reset"].values)


def run_smoother(th, logq):
    """th: dict of scalars (+ arrays a_r, b_r). Returns smoothed eps*, its sd, loglik."""
    qT, s_eta = jnp.exp(logq[0]), jnp.exp(logq[1])
    R = 0.1 ** 2 / 12 + 0.02 ** 2
    Q = jnp.diag(jnp.array([qT, s_eta ** 2]))
    eps0 = M.eps_allsky(w, M.n_eff(N, L, th["c_m"]), dTinv, th["a_r"][reg], th["b_r"][reg], th["p"], th["kappa"])

    def trans(x, k):
        fk = {c: f[c][k] for c in f}

        def body(i, T):
            return T + DT / NSUB * M.tendency(T, eps0[k] + x[1], fk, th, Fs)
        return jnp.array([jax.lax.fori_loop(0, NSUB, body, x[0]), x[1]])

    jac = jax.jacfwd(trans)

    def fstep(carry, k):
        xf, Pf = carry
        Fk = jac(xf, k - 1)
        xp_n = trans(xf, k - 1)
        Pp_n = Fk @ Pf @ Fk.T + Q
        x0 = jnp.array([jnp.nan_to_num(y[k], nan=f["Ta"][k]), 0.0])
        P0 = jnp.diag(jnp.array([R, P0_DE]))
        xp = jnp.where(rs[k], x0, xp_n)
        Pp = jnp.where(rs[k], P0, Pp_n)
        has = ~jnp.isnan(y[k])
        Sk = Pp[0, 0] + R
        Kg = Pp[:, 0] / Sk
        inn = jnp.nan_to_num(y[k] - xp[0])
        xu = jnp.where(has, xp + Kg * inn, xp)
        Pu = jnp.where(has, Pp - jnp.outer(Kg, Pp[0, :]), Pp)
        ll = jnp.where(has & ~rs[k], -0.5 * (jnp.log(2 * jnp.pi * Sk) + inn ** 2 / Sk), 0.0)
        return (xu, Pu), (xp, Pp, xu, Pu, jnp.where(rs[k], jnp.eye(2), Fk), ll)

    init = (jnp.array([y[0], 0.0]), jnp.diag(jnp.array([R, P0_DE])))
    ks = jnp.arange(len(y))
    _, (xp, Pp, xu, Pu, Fs_, ll) = jax.lax.scan(fstep, init, ks)

    def bstep(carry, k):
        xs_n, Ps_n = carry
        G = Pu[k] @ Fs_[k + 1].T @ jnp.linalg.inv(Pp[k + 1])
        xs = xu[k] + G @ (xs_n - xp[k + 1])
        Ps = Pu[k] + G @ (Ps_n - Pp[k + 1]) @ G.T
        last = rs[k + 1]
        xs = jnp.where(last, xu[k], xs)
        Ps = jnp.where(last, Pu[k], Ps)
        return (xs, Ps), (xs, Ps)

    _, (xs, Ps) = jax.lax.scan(bstep, (xu[-1], Pu[-1]), ks[:-1][::-1])
    xs = jnp.concatenate([xs[::-1], xu[-1:]])
    Ps = jnp.concatenate([Ps[::-1], Pu[-1:]])
    return eps0 + xs[:, 1], jnp.sqrt(Ps[:, 1, 1]), xs[:, 0], jnp.sum(ll)


def theta(i):
    return {k: post[k][i] for k in ["eps_m", "C", "a_h", "b_h", "n_h", "p", "kappa", "delta_s", "a_r", "b_r", "c_m", "f_dew"]}


if __name__ == "__main__":
    loc_t = S.index + pd.Timedelta(hours=7)
    train = (loc_t < "2025-09-01") if split == "fwd" else (loc_t >= "2025-09-01")
    mean_th = {k: jnp.asarray(np.mean(post[k], axis=0)) for k in ["eps_m", "C", "a_h", "b_h", "n_h", "p", "kappa", "delta_s", "a_r", "b_r", "c_m", "f_dew"]}
    tr_mask = jnp.asarray(train)

    # innovation likelihood restricted to training samples
    @jax.jit
    def nll_train(lq):
        return -run_smoother_ll(mean_th, lq, tr_mask)

    def run_smoother_ll(th, lq, mask):
        # filter-only likelihood (cheaper than smoothing)
        qT, s_eta = jnp.exp(lq[0]), jnp.exp(lq[1])
        R = 0.1 ** 2 / 12 + 0.02 ** 2
        Q = jnp.diag(jnp.array([qT, s_eta ** 2]))
        eps0 = M.eps_allsky(w, M.n_eff(N, L, th["c_m"]), dTinv, th["a_r"][reg], th["b_r"][reg], th["p"], th["kappa"])

        def trans(x, k):
            fk = {c: f[c][k] for c in f}

            def body(i, T):
                return T + DT / NSUB * M.tendency(T, eps0[k] + x[1], fk, th, Fs)
            return jnp.array([jax.lax.fori_loop(0, NSUB, body, x[0]), x[1]])
        jac = jax.jacfwd(trans)

        def fstep(carry, k):
            xf, Pf = carry
            Fk = jac(xf, k - 1)
            xp = jnp.where(rs[k], jnp.array([jnp.nan_to_num(y[k], nan=f["Ta"][k]), 0.0]), trans(xf, k - 1))
            Pp = jnp.where(rs[k], jnp.diag(jnp.array([R, P0_DE])), Fk @ Pf @ Fk.T + Q)
            has = ~jnp.isnan(y[k])
            Sk = Pp[0, 0] + R
            Kg = Pp[:, 0] / Sk
            inn = jnp.nan_to_num(y[k] - xp[0])
            xu = jnp.where(has, xp + Kg * inn, xp)
            Pu = jnp.where(has, Pp - jnp.outer(Kg, Pp[0, :]), Pp)
            ll = jnp.where(has & ~rs[k] & mask[k], -0.5 * (jnp.log(2 * jnp.pi * Sk) + inn ** 2 / Sk), 0.0)
            return (xu, Pu), ll
        _, ll = jax.lax.scan(fstep, (jnp.array([y[0], 0.0]), jnp.diag(jnp.array([R, P0_DE]))), jnp.arange(len(y)))
        return jnp.sum(ll)

    t0 = time.time()
    # likelihood surface over both noise terms (reported); left free, sigma_eta grows until
    # d_eps absorbs the fast wind-driven scatter of Tm, so it is fixed by the slow time scale
    # of Eq. (7) and only qT is estimated
    grid = []
    for lq_T in np.log(np.array([1e-3, 3e-3, 1e-2, 3e-2, 1e-1])):
        for lq_e in np.log(np.array([0.0005, 0.001, 0.003, 0.01, 0.03])):
            grid.append((lq_T, lq_e, float(nll_train(jnp.array([lq_T, lq_e])))))
    pd.DataFrame(grid, columns=["log_qT", "log_sigma_eta", "nll"]).to_csv(os.path.join(WORK, f"ekf_grid_{split}.csv"), index=False)
    lse = np.log(ETA_H / np.sqrt(12.0))
    res = minimize_scalar(lambda z: float(nll_train(jnp.array([z, lse]))), bounds=(np.log(1e-4), np.log(1.0)),
                          method="bounded", options={"xatol": 0.02})
    lq = np.array([res.x, lse])
    print("qT=%.2e K2  sigma_eta=%.2e per 5 min  (%.0f s)" % (np.exp(lq[0]), np.exp(lq[1]), time.time() - t0))

    rng = np.random.default_rng(7)
    idx = rng.choice(len(post["eps_m"]), NDRAW, replace=False)
    smooth = jax.jit(lambda th: run_smoother(th, jnp.asarray(lq))[:3])
    E = np.empty((NDRAW, len(S)), np.float32)
    SD = np.empty((NDRAW, len(S)), np.float32)
    T0 = time.time()
    for j, i in enumerate(idx):
        e, s, _ = smooth({k: jnp.asarray(v) for k, v in theta(i).items()})
        E[j], SD[j] = np.asarray(e), np.asarray(s)
        if j % 20 == 0:
            print("draw", j, round(time.time() - T0, 1), "s")
    # model-only emissivity (no residual state) for the same draws
    E0 = np.stack([np.asarray(M.eps_allsky(w, M.n_eff(N, L, post["c_m"][i]), dTinv, post["a_r"][i][reg], post["b_r"][i][reg], post["p"][i], post["kappa"][i])) for i in idx]).astype(np.float32)

    bad = ~np.isfinite(E).all(1) | (np.abs(E - E0) > 0.5).any(1)
    print("draws flagged unstable:", int(bad.sum()))
    he = S.index.ceil("1h")
    out = pd.DataFrame(index=S.index)
    out["hour"] = he
    out["eps_mean"] = E.mean(0)
    out["eps_sd_tot"] = np.sqrt(E.var(0) + (SD ** 2).mean(0))
    out["eps_model"] = E0.mean(0)
    out.to_pickle(os.path.join(WORK, f"retrieval5_{TAG}.pkl"))
    # hourly ensembles (draw-level hourly means and sd)
    grp = pd.Series(np.arange(len(S)), index=he).groupby(level=0)
    hours = list(grp.groups.keys())
    Eh = np.stack([E[:, v.values].mean(1) for _, v in grp], axis=1)
    SDh = np.stack([SD[:, v.values].mean(1) for _, v in grp], axis=1)
    E0h = np.stack([E0[:, v.values].mean(1) for _, v in grp], axis=1)
    nh = np.array([len(v) for _, v in grp])
    np.savez(os.path.join(WORK, f"retrieval_hourly_{TAG}.npz"), hours=np.array(hours, dtype="datetime64[ns]"),
             E=Eh, SD=SDh, E0=E0h, n=nh, draws=idx)
    json.dump({"qT": float(np.exp(lq[0])), "sigma_eta": float(np.exp(lq[1])), "n5": int(len(S)),
               "segments": int(reset.sum()), "hours": int(len(hours))},
              open(os.path.join(WORK, f"stats_ekf_{TAG}.json"), "w"), indent=1)
    print("done", round(time.time() - T0, 1), "s")




