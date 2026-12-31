"""Parameter-recovery test (Section 2.6): synthetic nocturnal series from Eqs. (1)-(6)
with known parameters, observed forcing and sensor-matched noise; 200 replicates."""
import json
import os
import time

import numpyro

numpyro.set_host_device_count(4)
import jax
import jax.numpy as jnp
import numpy as np
import pandas as pd
from numpyro.infer import MCMC, NUTS, init_to_value
from scipy.signal import savgol_filter

from common import WORK
from prep5 import load_segments
import model as M

NREP = int(os.environ.get("NREP", 200))
REP0, REP1 = int(os.environ.get("REP0", 0)), int(os.environ.get("REP1", NREP))   # shard of replicates
OUT = os.path.join(WORK, f"recovery_{REP0:03d}_{REP1:03d}.csv")
pre = json.load(open(os.path.join(WORK, "stats_preprocess.json")))
K = json.load(open(os.path.join(WORK, "stats_regimes.json")))["K"]
Fs = (1 + np.cos(np.radians(pre["tilt_fit"]))) / 2
post = dict(np.load(os.path.join(WORK, "posterior_fwd.npz")))
names = ["eps_m", "C", "a_h", "b_h", "n_h", "p", "kappa", "c_m", "f_dew", "delta_s", "a_r", "b_r"]
true = {k: np.mean(post[k], axis=0) for k in names}

S = load_segments()
S = S[(S.index + pd.Timedelta(hours=7)) < "2025-09-01"]
f = {c: jnp.asarray(S[c].values) for c in ["Ta", "v", "Td", "p"]}
reg = S["regime"].values
eps = np.asarray(M.eps_allsky(jnp.asarray(S["w"].values), M.n_eff(jnp.asarray(S["N"].values), jnp.asarray(S["lcc"].values), true["c_m"]),
                              jnp.asarray(S["dTinv"].values), true["a_r"][reg], true["b_r"][reg],
                              true["p"], true["kappa"]))
eps = jnp.asarray(eps)
th = {k: jnp.asarray(v) for k, v in true.items()}
rs = jnp.asarray(S["reset"].values)
y0 = jnp.asarray(S["Tm"].interpolate(limit_direction="both").values)


def step(T, k):
    fk = {c: f[c][k] for c in f}
    Tn = T
    for _ in range(20):
        Tn = Tn + 15.0 * M.tendency(Tn, eps[k], fk, th, Fs)
    T_next = jnp.where(rs[k + 1], y0[k + 1], Tn)
    return T_next, T_next


_, Tsim = jax.lax.scan(step, y0[0], jnp.arange(len(S) - 1))
Tsim = np.r_[float(y0[0]), np.asarray(Tsim)]
seg = np.cumsum(S["reset"].values)
hour = S.index.ceil("1h")


def make_hourly(rng):
    Tobs = np.round((Tsim + rng.normal(0, 0.05, len(Tsim))) / 0.1) * 0.1
    dT = np.empty_like(Tobs)
    for s in np.unique(seg):
        m = seg == s
        dT[m] = savgol_filter(Tobs[m], 5, 2, deriv=1, delta=300.0)
    df = pd.DataFrame({"Tm": Tobs, "dTdt": dT, "Ta": S["Ta"].values, "v": S["v"].values, "Td": S["Td"].values,
                       "p": S["p"].values, "w": S["w"].values, "N": S["N"].values, "lcc": S["lcc"].values, "dTinv": S["dTinv"].values,
                       "regime": reg, "hour": hour})
    g = df.groupby("hour")
    h = g.mean()
    h = h[g.size() >= 10]
    return {k: jnp.asarray(h[k].values) for k in ["Tm", "dTdt", "Ta", "v", "Td", "p", "w", "N", "lcc", "dTinv"]} | \
        {"regime": jnp.asarray(np.round(h["regime"].values).astype(int))}


rng = np.random.default_rng(11 + REP0)
d0 = make_hourly(rng)
print("synthetic hours per replicate:", len(d0["Tm"]))
init = {"eps_m": 0.85, "C": 11.0, "a_h": 14.0, "b_h": 6.8, "n_h": 0.8, "mu_a": 1.2, "mu_b": 3.0, "tau_a": 0.2,
        "tau_b": 0.3, "za": jnp.zeros(K), "zb": jnp.zeros(K), "p": 1.5, "kappa": 0.0, "delta_s": 0.3,
        "sigma_y": 0.5, "c_m": 0.5, "f_dew": 0.5}
mcmc = MCMC(NUTS(M.model, target_accept_prob=0.95, init_strategy=init_to_value(values=init)), num_warmup=500, num_samples=1000, num_chains=2,
            chain_method="parallel", progress_bar=False)
rows = pd.read_csv(OUT).to_dict(orient="records") if os.path.exists(OUT) else []   # resume a shard
done = {int(r["rep"]) for r in rows}
t0 = time.time()
for rep in range(REP0, REP1):
    # the noise stream is drawn for every replicate so a resumed shard reproduces the same data
    d = d0 if rep == REP0 else make_hourly(rng)
    if rep in done:
        continue
    mcmc.run(jax.random.PRNGKey(100 + rep), d, K, Fs)
    s = mcmc.get_samples()
    row = {"rep": rep}
    for k in names:
        v = np.asarray(s[k])
        tv = np.atleast_1d(true[k])
        v = v.reshape(len(v), -1)
        for i in range(v.shape[1]):
            nm = k if v.shape[1] == 1 else f"{k}[{i}]"
            lo, hi = np.quantile(v[:, i], [0.05, 0.95])
            row[nm + "_in90"] = bool(lo <= tv[i] <= hi)
            row[nm + "_err"] = float(np.median(v[:, i]) - tv[i])
    rows.append(row)
    if rep % 5 == 0:
        print(rep, round(time.time() - t0, 1), "s", flush=True)
        pd.DataFrame(rows).to_csv(OUT, index=False)
res = pd.DataFrame(rows)
res.to_csv(OUT, index=False)
cov = res[[c for c in res.columns if c.endswith("_in90")]].mean()
print(cov.round(3))
json.dump({"true": {k: np.atleast_1d(v).tolist() for k, v in true.items()}, "coverage": cov.to_dict(),
           "n_rep": NREP, "n_hours": int(len(d0["Tm"]))},
          open(OUT.replace(".csv", ".json"), "w"), indent=1)




