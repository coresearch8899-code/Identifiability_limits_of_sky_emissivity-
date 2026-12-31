"""End-to-end synthetic test of the target quantity (Section 2.6).

The synthetic truth is the calibrated law plus a random-walk residual d_eps (the process
assumed by the smoother). Module temperature is simulated at 15-s steps over the whole
record, sampled every 5 min with sensor noise and 0.1 K quantisation, and passed through the
real pipeline: Stage 1 on the training-year hours, Stage 2 (EKF + RTS smoother, q_T by
innovation likelihood on training samples only) over the record. Coverage, bias and RMSE of
hourly emissivity and longwave flux are scored on the hold-out year.

VARIANT=base uses the priors of the paper; VARIANT=wideC widens the log-sd of the C prior
from 0.3 to 1.0 (diagnostic for the coverage of C)."""
import json
import os
import time

VARIANT = os.environ.get("VARIANT", "base")
if VARIANT == "wideC":
    os.environ["C_PRIOR_SD"] = "1.0"
if VARIANT == "fluxlik":
    os.environ["LIK"] = "flux"
if VARIANT == "ar1":
    os.environ["LIK"] = "ar1"

import numpyro

numpyro.set_host_device_count(2)
import jax
import jax.numpy as jnp
import numpy as np
import pandas as pd
from numpyro.infer import MCMC, NUTS, init_to_value
from scipy.signal import savgol_filter

from common import SIGMA, WORK
from prep5 import load_segments
import model as M

REP0, REP1 = int(os.environ.get("REP0", 0)), int(os.environ.get("REP1", 50))
OUT = os.path.join(WORK, f"e2e_{VARIANT}_{REP0:03d}_{REP1:03d}.csv")
NDRAW, DT, NSUB = 50, 300.0, 20
S_ETA = 0.01 / np.sqrt(12.0)          # drift of d_eps per 5 min (0.01 per hour), as in Stage 2
P0_DE = 0.04 ** 2
R_OBS = 0.1 ** 2 / 12 + 0.02 ** 2

pre = json.load(open(os.path.join(WORK, "stats_preprocess.json")))
K = json.load(open(os.path.join(WORK, "stats_regimes.json")))["K"]
Fs = (1 + np.cos(np.radians(pre["tilt_fit"]))) / 2
post = dict(np.load(os.path.join(WORK, "posterior_fwd.npz")))
names = ["eps_m", "C", "a_h", "b_h", "n_h", "p", "kappa", "c_m", "f_dew", "delta_s", "a_r", "b_r"]
true = {k: np.mean(post[k], axis=0) for k in names}

S = load_segments()
lt = S.index + pd.Timedelta(hours=7)
train5 = np.asarray(lt < "2025-09-01")
f = {c: jnp.asarray(S[c].values) for c in ["Ta", "v", "Td", "p"]}
w, N, L = jnp.asarray(S["w"].values), jnp.asarray(S["N"].values), jnp.asarray(S["lcc"].values)
dTinv = jnp.asarray(S["dTinv"].values)
reg_np = S["regime"].values.astype(int)
reg = jnp.asarray(reg_np)
rs_np = S["reset"].values.astype(bool)
rs = jnp.asarray(rs_np)
y_real = jnp.asarray(S["Tm"].interpolate(limit_direction="both").values)
seg = np.cumsum(rs_np)
th_true = {k: jnp.asarray(v) for k, v in true.items()}
# VARIANT=struct: structural mismatch in the synthetic truth only (the fitted model is unchanged): roof deck 1 K colder than
# the air, and a sensor-to-glass offset that drifts linearly from delta_s - 0.2 K to delta_s + 0.2 K over every night segment
STRUCT = VARIANT == "struct"
pos_in_seg = np.zeros(len(rs_np))
for s_ in np.unique(seg):
    msk = seg == s_
    pos_in_seg[msk] = np.linspace(-1.0, 1.0, msk.sum()) if msk.sum() > 1 else 0.0
DS_TRUE = jnp.asarray(true["delta_s"] + (0.2 if STRUCT else 0.0) * pos_in_seg)
DT_ROOF = -1.0 if STRUCT else 0.0
eps_law =np.asarray(M.eps_allsky(w, M.n_eff(N, L, true["c_m"]), dTinv, true["a_r"][reg_np], true["b_r"][reg_np],
                                  true["p"], true["kappa"]))

# hourly groups (hour ending), as in Stage 2 and the validation
he = S.index.ceil("1h")
codes, hours = pd.factorize(he)
nh = np.bincount(codes)
TaK_h = np.bincount(codes, S["Ta"].values + 273.15) / nh
V_h, W_h, N_h = (np.bincount(codes, S[c].values) / nh for c in ("v", "w", "N"))
HDIR = os.path.join(WORK, "e2e_hourly")
os.makedirs(HDIR, exist_ok=True)
test_h = np.asarray((hours + pd.Timedelta(hours=7)) >= "2025-09-01") & (nh >= 10)


def hmean(x):
    """Hourly means of a (..., n5) array."""
    x = np.atleast_2d(x)
    return np.stack([np.bincount(codes, r) / nh for r in x])


@jax.jit
def simulate(eps):
    def step(T, k):
        fk = {c: f[c][k] for c in f}
        thk = th_true | {"delta_s": DS_TRUE[k], "dT_roof": DT_ROOF}
        Tn = T
        for _ in range(NSUB):
            Tn = Tn + DT / NSUB * M.tendency(Tn, eps[k], fk, thk, Fs)
        Tn = jnp.where(rs[k + 1], y_real[k + 1], Tn)
        return Tn, Tn
    _, out = jax.lax.scan(step, y_real[0], jnp.arange(len(eps) - 1))
    return jnp.concatenate([y_real[:1], out])


def smoother(th, lq, y, mask):
    """EKF + RTS smoother of Stage 2 with the observation series as an argument."""
    Q = jnp.diag(jnp.array([jnp.exp(lq), S_ETA ** 2]))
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
        xp = jnp.where(rs[k], jnp.array([y[k], 0.0]), trans(xf, k - 1))
        Pp = jnp.where(rs[k], jnp.diag(jnp.array([R_OBS, P0_DE])), Fk @ Pf @ Fk.T + Q)
        Sk = Pp[0, 0] + R_OBS
        Kg = Pp[:, 0] / Sk
        inn = y[k] - xp[0]
        xu = xp + Kg * inn
        Pu = Pp - jnp.outer(Kg, Pp[0, :])
        ll = jnp.where(~rs[k] & mask[k], -0.5 * (jnp.log(2 * jnp.pi * Sk) + inn ** 2 / Sk), 0.0)
        return (xu, Pu), (xp, Pp, xu, Pu, jnp.where(rs[k], jnp.eye(2), Fk), ll)

    ks = jnp.arange(len(y))
    _, (xp, Pp, xu, Pu, Fk, ll) = jax.lax.scan(fstep, (jnp.array([y[0], 0.0]), jnp.diag(jnp.array([R_OBS, P0_DE]))), ks)

    def bstep(carry, k):
        xs_n, Ps_n = carry
        G = Pu[k] @ Fk[k + 1].T @ jnp.linalg.inv(Pp[k + 1])
        xs = jnp.where(rs[k + 1], xu[k], xu[k] + G @ (xs_n - xp[k + 1]))
        Ps = jnp.where(rs[k + 1], Pu[k], Pu[k] + G @ (Ps_n - Pp[k + 1]) @ G.T)
        return (xs, Ps), (xs, Ps)

    _, (xs, Ps) = jax.lax.scan(bstep, (xu[-1], Pu[-1]), ks[:-1][::-1])
    xs = jnp.concatenate([xs[::-1], xu[-1:]])
    Ps = jnp.concatenate([Ps[::-1], Pu[-1:]])
    return eps0 + xs[:, 1], jnp.sqrt(Ps[:, 1, 1]), jnp.sum(ll)


smooth_j = jax.jit(smoother)
mask_tr = jnp.asarray(train5)


def hourly_fit_data(Tobs):
    dT = np.full_like(Tobs, np.nan)
    for s in np.unique(seg[train5]):
        m = seg == s
        dT[m] = savgol_filter(Tobs[m], 5, 2, deriv=1, delta=DT)
    df = pd.DataFrame({"Tm": Tobs, "dTdt": dT, "Ta": S["Ta"].values, "v": S["v"].values, "Td": S["Td"].values,
                       "p": S["p"].values, "w": S["w"].values, "N": S["N"].values, "lcc": S["lcc"].values,
                       "dTinv": S["dTinv"].values, "regime": reg_np, "hour": he})[train5]
    g = df.groupby("hour")
    h = g.mean()
    h = h[g.size() >= 10]
    return {k: jnp.asarray(h[k].values) for k in ["Tm", "dTdt", "Ta", "v", "Td", "p", "w", "N", "lcc", "dTinv"]} | \
        {"regime": jnp.asarray(np.round(h["regime"].values).astype(int))} | M.resid_index(h.index)


def scores(ens, truth, TaK):
    """ens: (M, n) hourly ensemble; truth: (n,). Emissivity and flux (W m-2) scores."""
    mu = ens.mean(0)
    q = np.quantile(ens, [0.05, 0.25, 0.75, 0.95], axis=0)
    d = mu - truth
    dL = d * SIGMA * TaK ** 4
    return {"MBE": float(d.mean()), "RMSE": float(np.sqrt((d ** 2).mean())), "RMSE_Wm2": float(np.sqrt((dL ** 2).mean())),
            "MBE_Wm2": float(dL.mean()), "cov50": float(np.mean((truth >= q[1]) & (truth <= q[2]))),
            "cov90": float(np.mean((truth >= q[0]) & (truth <= q[3]))), "width90": float(np.mean(q[3] - q[0]))}


init = {"eps_m": 0.85, "C": 11.0, "a_h": 14.0, "b_h": 6.8, "n_h": 0.8, "mu_a": 1.2, "mu_b": 3.0, "tau_a": 0.2,
        "tau_b": 0.3, "za": jnp.zeros(K), "zb": jnp.zeros(K), "p": 1.5, "kappa": 0.0, "delta_s": 0.3,
        "sigma_y": 0.5, "c_m": 0.5, "f_dew": 0.5}
if M.LIK == "flux":
    init["sigma_q"] = init.pop("sigma_y") * 20.0
if M.LIK == "ar1":
    init["phi"] = 0.0
mcmc = None
rows = pd.read_csv(OUT).to_dict(orient="records") if os.path.exists(OUT) else []
done = {int(r["rep"]) for r in rows}
QGRID = np.log([1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2, 1e-1])
t0 = time.time()
for rep in range(REP0, REP1):
    if rep in done:
        continue
    rng = np.random.default_rng(5000 + rep)          # same synthetic data in both variants
    de = np.empty(len(S))
    for k in range(len(S)):
        de[k] = rng.normal(0, 0.02) if rs_np[k] else de[k - 1] + rng.normal(0, S_ETA)
    eps_true = eps_law + de
    Tsim = np.asarray(simulate(jnp.asarray(eps_true)))
    Tobs = np.round((Tsim + rng.normal(0, 0.05, len(Tsim))) / 0.1) * 0.1
    # Stage 1
    dh = hourly_fit_data(Tobs)
    if mcmc is None:        # the number of synthetic hours is the same in every replicate
        if M.FINAL["resid"]:
            init["z_de"] = jnp.zeros(len(dh["Tm"]))
        mcmc = MCMC(NUTS(M.model, target_accept_prob=0.95, init_strategy=init_to_value(values=init)), num_warmup=500,
                    num_samples=1000, num_chains=2, chain_method="parallel", progress_bar=False)
    mcmc.run(jax.random.PRNGKey(900 + rep), dh, K, Fs)
    s = {k: np.asarray(v) for k, v in mcmc.get_samples().items() if k != "z_de"}
    row = {"rep": rep}
    for k in names:
        v = s[k].reshape(len(s[k]), -1)
        tv = np.atleast_1d(true[k])
        for i in range(v.shape[1]):
            nm = k if v.shape[1] == 1 else f"{k}[{i}]"
            lo, hi = np.quantile(v[:, i], [0.05, 0.95])
            row[nm + "_in90"] = bool(lo <= tv[i] <= hi)
            row[nm + "_err"] = float(np.median(v[:, i]) - tv[i])
    # Stage 2: q_T by innovation likelihood on training samples only
    y = jnp.asarray(Tobs)
    mth = {k: jnp.asarray(np.mean(s[k], axis=0)) for k in names}
    lls = [float(smooth_j(mth, jnp.asarray(q), y, mask_tr)[2]) for q in QGRID]
    lq = float(QGRID[int(np.argmax(lls))])
    idx = rng.choice(len(s["C"]), NDRAW, replace=False)
    E, SD, E0 = [], [], []
    for i in idx:
        th = {k: jnp.asarray(s[k][i]) for k in names}
        e, sd, _ = smooth_j(th, jnp.asarray(lq), y, mask_tr)
        E.append(np.asarray(e))
        SD.append(np.asarray(sd))
        E0.append(np.asarray(M.eps_allsky(w, M.n_eff(N, L, s["c_m"][i]), dTinv, s["a_r"][i][reg_np], s["b_r"][i][reg_np],
                                          s["p"][i], s["kappa"][i])))
    Eh, SDh, E0h = hmean(np.array(E))[:, test_h], hmean(np.array(SD))[:, test_h], hmean(np.array(E0))[:, test_h]
    truth = hmean(eps_true)[0, test_h]
    truth_law = hmean(eps_law)[0, test_h]
    TaK = TaK_h[test_h]
    ens = np.concatenate([Eh + SDh * rng.standard_normal(Eh.shape) for _ in range(4)])
    for tag, en, tr in [("ret", ens, truth), ("law", E0h, truth), ("lawpart", E0h, truth_law)]:
        row.update({f"{tag}_{k}": v for k, v in scores(en, tr, TaK).items()})
    row.update(qT=float(np.exp(lq)), n_test_hours=int(test_h.sum()), resid_sd=float(np.std(truth - truth_law)),
               unstable=int((~np.isfinite(np.array(E))).any(1).sum()))
    # hourly test-year series for interval recalibration and stratified scores (25_uncertainty_recalibration.py)
    np.savez(os.path.join(HDIR, f"{VARIANT}_{rep:03d}.npz"), truth=truth, truth_law=truth_law, TaK=TaK,
             ret_mu=Eh.mean(0), ret_sd=np.sqrt(Eh.var(0) + (SDh ** 2).mean(0)), law_mu=E0h.mean(0), law_sd=E0h.std(0),
             v=V_h[test_h], w=W_h[test_h], N=N_h[test_h], post_ah=float(np.mean(s["a_h"])), post_bh=float(np.mean(s["b_h"])))
    rows.append(row)
    pd.DataFrame(rows).to_csv(OUT, index=False)
    print(rep, round(time.time() - t0, 1), "s", {k: round(row[k], 3) for k in ["ret_RMSE", "ret_cov90", "law_RMSE", "lawpart_cov90"]},
          flush=True)
print("done", OUT)
