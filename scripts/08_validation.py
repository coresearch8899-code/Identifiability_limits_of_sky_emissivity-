"""Validation against the ERA5 reference, benchmarking and forward check (Section 2.7).

usage: py 08_validation.py fwd|rev
"""
import json
import os
import sys

import jax
import jax.numpy as jnp
import numpy as np
import pandas as pd

from common import SIGMA, WORK, esat
from prep5 import load_segments
import model as M

split = sys.argv[1] if len(sys.argv) > 1 else "fwd"
TAG = split + (sys.argv[2] if len(sys.argv) > 2 else "")
hr = pd.read_pickle(os.path.join(WORK, "hourly.pkl"))
pre = json.load(open(os.path.join(WORK, "stats_preprocess.json")))
Fs = (1 + np.cos(np.radians(pre["tilt_fit"]))) / 2
post = dict(np.load(os.path.join(WORK, f"posterior_{split}.npz")))
R = np.load(os.path.join(WORK, f"retrieval_hourly_{TAG}.npz"))
hours = pd.DatetimeIndex(R["hours"])

loc_t = hours + pd.Timedelta(hours=7)
test = (loc_t >= "2025-09-01") if split == "fwd" else (loc_t < "2025-09-01")
H = hr.reindex(hours)
TaK = H["Ta"].values + 273.15
ref = H["strd"].values / (SIGMA * TaK ** 4)
ref_c = H["strdc"].values / (SIGMA * TaK ** 4)
sel = (test & (R["n"] >= 10) & np.isfinite(ref) & H["use"].fillna(False).values.astype(bool)
       & np.isfinite(R["E"]).all(0) & np.isfinite(R["E0"]).all(0))
SIG_REF = 0.025   # assumed 1-sigma error of the ERA5 emissivity reference (about 10 W m-2)
print("test hours:", int(sel.sum()))

# ---------- benchmarks (station Ta, e from the adjusted dew point) ----------
e = esat(H["Td"].values)
T = TaK
w_pr = 46.5 * e / T
bench_clr = {
    "Brunt (1932)": 0.52 + 0.065 * np.sqrt(e),
    "Swinbank (1963)": 9.365e-6 * T ** 2,
    "Idso and Jackson (1969)": 1 - 0.261 * np.exp(-7.77e-4 * (273.0 - T) ** 2),
    "Brutsaert (1975)": 1.24 * (e / T) ** (1 / 7),
    "Prata (1996)": 1 - (1 + w_pr) * np.exp(-np.sqrt(1.2 + 3.0 * w_pr)),
    "Dilley and O'Brien (1998)": (59.38 + 113.7 * (T / 273.16) ** 6 + 96.96 * np.sqrt(465 * e / T / 25)) / (SIGMA * T ** 4),
}
Ncl = np.clip(H["tcc"].values, 0, 1)
bench = {k: Ncl + (1 - Ncl) * v for k, v in bench_clr.items()}       # Crawford and Duchon (1999)


def det(pred, obs):
    m = np.isfinite(pred) & np.isfinite(obs)
    d = pred[m] - obs[m]
    return {"n": int(m.sum()), "MBE": d.mean(), "RMSE": np.sqrt((d ** 2).mean()), "r": np.corrcoef(pred[m], obs[m])[0, 1]}


def crps_ens(ens, obs):
    """ens: (M, n). Fair-free empirical CRPS averaged over n."""
    ens = np.sort(ens, axis=0)
    M_ = ens.shape[0]
    t1 = np.abs(ens - obs).mean(0)
    i = np.arange(1, M_ + 1)[:, None]
    t2 = ((2 * i - M_ - 1) * ens).sum(0) / (M_ * M_)
    return float(np.mean(t1 - t2))


rng = np.random.default_rng(3)
E, SD, E0 = R["E"][:, sel], R["SD"][:, sel], R["E0"][:, sel]
ens = np.concatenate([E + SD * rng.standard_normal(E.shape) for _ in range(4)])
obs = ref[sel]
rows = {}
rows["Retrieval (this study)"] = det(ens.mean(0), obs) | {"CRPS": crps_ens(ens, obs)}
q = np.quantile(ens, [0.05, 0.25, 0.75, 0.95], axis=0)
rows["Retrieval (this study)"].update(cov50=float(np.mean((obs >= q[1]) & (obs <= q[2]))),
                                      cov90=float(np.mean((obs >= q[0]) & (obs <= q[3]))))
q0 = np.quantile(E0, [0.05, 0.25, 0.75, 0.95], axis=0)
rows["Proposed law, Eqs. (5)-(6)"] = det(E0.mean(0), obs) | {"CRPS": crps_ens(E0, obs),
                                                             "cov50": float(np.mean((obs >= q0[1]) & (obs <= q0[2]))),
                                                             "cov90": float(np.mean((obs >= q0[0]) & (obs <= q0[3])))}
# coverage once the reference's own error is admitted (ensemble convolved with N(0, SIG_REF))
for name, en in [("Retrieval (this study)", ens), ("Proposed law, Eqs. (5)-(6)", E0)]:
    er = en + SIG_REF * rng.standard_normal(en.shape)
    qq = np.quantile(er, [0.05, 0.25, 0.75, 0.95], axis=0)
    rows[name].update(cov50_ref=float(np.mean((obs >= qq[1]) & (obs <= qq[2]))),
                      cov90_ref=float(np.mean((obs >= qq[0]) & (obs <= qq[3]))))
for k, v in bench.items():
    rows[k] = det(v[sel], obs) | {"CRPS": float(np.mean(np.abs(v[sel] - obs)))}
tab = pd.DataFrame(rows).T
best = tab.loc[list(bench), "RMSE"].min()
best_name = tab.loc[list(bench), "RMSE"].idxmin()
tab["SS"] = 1 - tab["RMSE"] / best
tab.to_csv(os.path.join(WORK, f"validation_{TAG}.csv"))
print(tab.round(4).to_string())

# ---------- by regime and by month ----------
reg = H["regime"].values[sel]
byreg = []
for r in np.unique(reg[np.isfinite(reg)]):
    m = reg == r
    a = det(ens.mean(0)[m], obs[m])
    b = det(bench[best_name][sel][m], obs[m])
    c = det(E0.mean(0)[m], obs[m])
    byreg.append({"regime": int(r), "n": a["n"], "ret_MBE": a["MBE"], "ret_RMSE": a["RMSE"], "law_RMSE": c["RMSE"],
                  "best_bench_RMSE": b["RMSE"], "ret_r": a["r"]})
pd.DataFrame(byreg).to_csv(os.path.join(WORK, f"validation_regime_{TAG}.csv"), index=False)
print(pd.DataFrame(byreg).round(4))

# ---------- clear-sky check against strdc (N < 0.1) ----------
clr = sel & (Ncl < 0.1)
rr = H["regime"].values
clear_rows = {}
if clr.sum() > 0:
    rc = rr[clr].astype(int)
    w = H["tcwv"].values[clr]
    ecl = np.mean([np.asarray(M.eps_clear(w, post["a_r"][i][rc], post["b_r"][i][rc])) for i in R["draws"]], axis=0)
    clear_rows["Proposed clear-sky law, Eq. (5)"] = det(ecl, ref_c[clr])
    for k, v in bench_clr.items():
        clear_rows[k] = det(v[clr], ref_c[clr])
ctab = pd.DataFrame(clear_rows).T
ctab.to_csv(os.path.join(WORK, f"clearsky_{TAG}.csv"))
print(ctab.round(4))

# ---------- forward check: Eq. (1) driven by different emissivities ----------
S = load_segments()
r5 = pd.read_pickle(os.path.join(WORK, f"retrieval5_{TAG}.pkl"))
S = S.join(r5[["eps_mean", "eps_model"]])
lt = S.index + pd.Timedelta(hours=7)
S = S[(lt >= "2025-09-01") if split == "fwd" else (lt < "2025-09-01")]
he = S.index.ceil("1h")
Hs = hr.reindex(he)
TaK5 = S["Ta"].values + 273.15
eps_era = (Hs["strd"].values / (SIGMA * (Hs["Ta"].values + 273.15) ** 4))
e5 = esat(S["Td"].values)
w5 = 46.5 * e5 / TaK5
bb = {"Brunt (1932)": lambda: 0.52 + 0.065 * np.sqrt(e5),
      "Swinbank (1963)": lambda: 9.365e-6 * TaK5 ** 2,
      "Idso and Jackson (1969)": lambda: 1 - 0.261 * np.exp(-7.77e-4 * (273.0 - TaK5) ** 2),
      "Brutsaert (1975)": lambda: 1.24 * (e5 / TaK5) ** (1 / 7),
      "Prata (1996)": lambda: 1 - (1 + w5) * np.exp(-np.sqrt(1.2 + 3.0 * w5)),
      "Dilley and O'Brien (1998)": lambda: (59.38 + 113.7 * (TaK5 / 273.16) ** 6 + 96.96 * np.sqrt(465 * e5 / TaK5 / 25)) / (SIGMA * TaK5 ** 4)}
N5 = np.clip(S["N"].values, 0, 1)
eps_bb = N5 + (1 - N5) * bb[best_name]()
th = {k: jnp.asarray(np.mean(post[k], axis=0)) for k in ["eps_m", "C", "a_h", "b_h", "n_h", "delta_s", "f_dew"]}
f = {c: jnp.asarray(S[c].values) for c in ["Ta", "v", "Td", "p"]}
rs = jnp.asarray(S["reset"].values)
y = jnp.asarray(S["Tm"].interpolate(limit_direction="both").values)


def simulate(eps):
    eps = jnp.asarray(eps)

    def step(T, k):
        fk = {c: f[c][k] for c in f}
        Tn = T
        for _ in range(20):
            Tn = Tn + 15.0 * M.tendency(Tn, eps[k], fk, th, Fs)
        Tn = jnp.where(rs[k + 1], y[k + 1], Tn)
        return Tn, Tn
    _, out = jax.lax.scan(step, jnp.asarray(y[0]), jnp.arange(len(y) - 1))
    return np.r_[float(y[0]), np.asarray(out)]


fw = {}
obsT = S["Tm"].values
for name, eps in [("Retrieved eps*", S["eps_mean"].values), ("Proposed law, Eqs. (5)-(6)", S["eps_model"].values),
                  ("ERA5 reference", eps_era), (best_name + " + CD", eps_bb)]:
    Tp = simulate(np.nan_to_num(eps, nan=np.nanmean(eps)))
    m = np.isfinite(obsT) & ~S["reset"].values
    d = Tp[m] - obsT[m]
    fw[name] = {"MBE_K": d.mean(), "RMSE_K": np.sqrt((d ** 2).mean()), "n": int(m.sum())}
ftab = pd.DataFrame(fw).T
ftab.to_csv(os.path.join(WORK, f"forward_{TAG}.csv"))
print(ftab.round(3))
json.dump({"best_benchmark": best_name, "n_test_hours": int(sel.sum()), "n_clear": int(clr.sum())},
          open(os.path.join(WORK, f"stats_validation_{TAG}.json"), "w"), indent=1)
# hourly series for figures
pd.DataFrame({"ref": ref, "ref_c": ref_c, "ret": R["E"].mean(0), "ret_sd": np.sqrt(R["E"].var(0) + (R["SD"] ** 2).mean(0)),
              "law": R["E0"].mean(0), "best": bench[best_name], "test": test, "sel": sel,
              "tcwv": H["tcwv"].values, "tcc": H["tcc"].values, "regime": H["regime"].values},
             index=hours).to_pickle(os.path.join(WORK, f"hourly_eval_{TAG}.pkl"))




