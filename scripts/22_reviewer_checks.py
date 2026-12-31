"""Additional checks on the hold-out year (forward split):

1. Leakage audit: dew-point quantile mapping and monsoon regimes refitted on the training period only;
   validation repeated on hours without dew-point substitution.
2. Stratified validation (sky class, regime, precipitable-water tercile) against ERA5 and CERES, in
   emissivity and in W m-2.
3. Night-block bootstrap of RMSE differences between estimates.
4. Module-temperature prediction modes: one-step-ahead (5 min) EKF prediction, persistence and the law
   without the residual state; open-loop simulations are in 08_validation.py.
Outputs: work/checks_*.csv and work/stats_checks.json."""
import json
import os
import pickle

import jax
import jax.numpy as jnp
import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import StandardScaler

from ceres import aligned
from common import SIGMA, WORK, esat
from prep5 import load_segments
import model as M

rng = np.random.default_rng(22)
hr = pd.read_pickle(os.path.join(WORK, "hourly.pkl"))
era = pd.read_pickle(os.path.join(WORK, "era5_site_hourly.pkl"))
ev = pd.read_pickle(os.path.join(WORK, "hourly_eval_fwd.pkl"))
post = dict(np.load(os.path.join(WORK, "posterior_fwd.npz")))
pm = {k: np.mean(post[k], axis=0) for k in post}
out = {}
ev = ev[ev["sel"]].copy()
H = hr.loc[ev.index]
TaK = H["Ta"].values + 273.15
LW = SIGMA * TaK ** 4                       # emissivity -> W m-2
ev["cer"] = aligned("site")["lw"].reindex(ev.index).values / LW
night = (ev.index + pd.Timedelta(hours=7) - pd.Timedelta(hours=12)).normalize()


def bench_all(Td, T, N):
    e = esat(Td)
    w = 46.5 * e / T
    clr = {"Brunt + CD": 0.52 + 0.065 * np.sqrt(e), "Swinbank + CD": 9.365e-6 * T ** 2,
           "Idso-Jackson + CD": 1 - 0.261 * np.exp(-7.77e-4 * (273.0 - T) ** 2), "Brutsaert + CD": 1.24 * (e / T) ** (1 / 7),
           "Prata + CD": 1 - (1 + w) * np.exp(-np.sqrt(1.2 + 3.0 * w)),
           "Dilley-O'Brien + CD": (59.38 + 113.7 * (T / 273.16) ** 6 + 96.96 * np.sqrt(465 * e / T / 25)) / (SIGMA * T ** 4)}
    return {k: N + (1 - N) * v for k, v in clr.items()}


Ncl = np.clip(H["tcc"].values, 0, 1)
B = bench_all(H["Td"].values, TaK, Ncl)
EST = {"Retrieval": ev["ret"].values, "Proposed law": ev["law"].values} | B


def met(p, r, lw):
    m = np.isfinite(p) & np.isfinite(r)
    d = p[m] - r[m]
    return {"n": int(m.sum()), "MBE": float(d.mean()), "RMSE": float(np.sqrt((d ** 2).mean())),
            "MBE_Wm2": float((d * lw[m]).mean()), "RMSE_Wm2": float(np.sqrt(((d * lw[m]) ** 2).mean()))}


# ---------------- 0. flux units for the main comparison ----------------
rows = []
for k, v in EST.items():
    for refn in ("ref", "cer"):
        rows.append({"estimate": k, "reference": "ERA5" if refn == "ref" else "CERES"} | met(v, ev[refn].values, LW))
flux = pd.DataFrame(rows)
flux.to_csv(os.path.join(WORK, "checks_flux.csv"), index=False)
print(flux.round(3).to_string())

# ---------------- 1a. dew-point quantile mapping fitted on the training year only ----------------
lt = hr.index + pd.Timedelta(hours=7)
trainY = (lt >= "2024-09-01") & (lt < "2025-09-01")
unsat = (hr["sat_frac"] == 0) & hr["Td_st"].notna() & hr["d2m"].notna()
q = np.linspace(0.005, 0.995, 199)


def qmap_fit(mask):
    qe, qs = np.quantile(hr.loc[mask, "d2m"], q), np.quantile(hr.loc[mask, "Td_st"], q)

    def f(x):
        x = np.asarray(x, float)
        y = np.interp(x, qe, qs)
        y[x < qe[0]] = x[x < qe[0]] + (qs[0] - qe[0])
        y[x > qe[-1]] = x[x > qe[-1]] + (qs[-1] - qe[-1])
        return y
    return f


qm_tr = qmap_fit(unsat & trainY)
Td_tr = np.where(H["sat_frac"] > 0, np.minimum(qm_tr(H["d2m"].values), H["Ta"].values), H["Td_st"].values)
sub = H["sat_frac"].values > 0
B_tr = bench_all(Td_tr, TaK, Ncl)
out["qm_train_only"] = {"test_hours_substituted": int(sub.sum()), "share_substituted": float(sub.mean()),
                        "mean_abs_dTd_K": float(np.abs(Td_tr - H["Td"].values)[sub].mean()),
                        "max_abs_dRMSE_bench_ERA5": float(max(abs(met(B_tr[k], ev["ref"].values, LW)["RMSE"]
                                                                 - met(B[k], ev["ref"].values, LW)["RMSE"]) for k in B))}
# validation restricted to hours with measured dew point (no substitution)
rows = []
for k in ["Retrieval", "Proposed law", "Swinbank + CD", "Brunt + CD", "Dilley-O'Brien + CD"]:
    for refn, lab in (("ref", "ERA5"), ("cer", "CERES")):
        a, b = met(EST[k][~sub], ev[refn].values[~sub], LW[~sub]), met(EST[k][sub], ev[refn].values[sub], LW[sub])
        rows.append({"estimate": k, "reference": lab, "RMSE_measured_Td": a["RMSE"], "n_measured": a["n"],
                     "RMSE_substituted_Td": b["RMSE"], "n_substituted": b["n"]})
pd.DataFrame(rows).to_csv(os.path.join(WORK, "checks_dewpoint.csv"), index=False)
print(pd.DataFrame(rows).round(3).to_string())

# ---------------- 1b. monsoon regimes fitted on the training period only ----------------
rm = pickle.load(open(os.path.join(WORK, "regime_model.pkl"), "rb"))
daily = pd.read_pickle(os.path.join(WORK, "regimes_daily.pkl"))
X = daily[rm["feat"]].values
tr_d = daily.index < "2025-09-01"
sc = StandardScaler().fit(X[tr_d])
g = GaussianMixture(rm["K"], covariance_type="full", n_init=10, random_state=42).fit(sc.transform(X[tr_d]))
lab_new = g.predict(sc.transform(X))
conf = pd.crosstab(daily["regime"].values[tr_d], lab_new[tr_d]).reindex(index=range(rm["K"]), columns=range(rm["K"]), fill_value=0)
ri, ci = linear_sum_assignment(-conf.values)
remap = {c: r for r, c in zip(ri, ci)}
lab_new = np.array([remap[l] for l in lab_new])
te_d = ~tr_d
reg_new = pd.Series(lab_new, index=daily.index)
day_local = (ev.index - pd.Timedelta(hours=1) + pd.Timedelta(hours=7)).normalize()
r_old = H["regime"].values.astype(int)
r_new = reg_new.reindex(day_local).values.astype(int)


def law_eps(r):
    Ne = M.n_eff(jnp.asarray(H["tcc"].values), jnp.asarray(H["lcc"].values), pm["c_m"])
    return np.asarray(M.eps_allsky(jnp.asarray(H["tcwv"].values), Ne, jnp.asarray(H["dTinv"].values), pm["a_r"][r], pm["b_r"][r],
                                   pm["p"], pm["kappa"]))


l_old, l_new = law_eps(r_old), law_eps(r_new)
out["regimes_train_only"] = {"agreement_test_days": float(np.mean(daily["regime"].values[te_d] == lab_new[te_d])),
                             "agreement_test_hours": float(np.mean(r_old == r_new)),
                             "law_RMSE_ERA5_original": met(l_old, ev["ref"].values, LW)["RMSE"],
                             "law_RMSE_ERA5_train_only": met(l_new, ev["ref"].values, LW)["RMSE"],
                             "law_RMSE_CERES_original": met(l_old, ev["cer"].values, LW)["RMSE"],
                             "law_RMSE_CERES_train_only": met(l_new, ev["cer"].values, LW)["RMSE"]}

# ---------------- 2. stratified validation ----------------
w = H["tcwv"].values
strata = {"Sky: clear (N < 0.3)": Ncl < 0.3, "Sky: partly cloudy (0.3-0.7)": (Ncl >= 0.3) & (Ncl <= 0.7),
          "Sky: overcast (N > 0.7)": Ncl > 0.7}
t1, t2 = np.quantile(w, [1 / 3, 2 / 3])
strata |= {f"w: low (< {t1:.1f} cm)": w < t1, f"w: middle ({t1:.1f}-{t2:.1f} cm)": (w >= t1) & (w < t2),
           f"w: high (>= {t2:.1f} cm)": w >= t2}
names = ["R1 dry westerly", "R2 north-east easterly", "R3 transitional moist", "R4 south-west monsoon"]
strata |= {f"Regime: {names[r]}": r_old == r for r in range(4)}
rows = []
for sname, msk in strata.items():
    for k in ["Retrieval", "Proposed law", "Swinbank + CD", "Brunt + CD", "Dilley-O'Brien + CD"]:
        a = met(EST[k][msk], ev["ref"].values[msk], LW[msk])
        c = met(EST[k][msk], ev["cer"].values[msk], LW[msk])
        rows.append({"stratum": sname, "estimate": k, "n": a["n"], "n_CERES": c["n"], "MBE_ERA5": a["MBE"], "RMSE_ERA5": a["RMSE"],
                     "RMSE_ERA5_Wm2": a["RMSE_Wm2"], "MBE_CERES": c["MBE"], "RMSE_CERES": c["RMSE"], "RMSE_CERES_Wm2": c["RMSE_Wm2"]})
strat = pd.DataFrame(rows)
strat.to_csv(os.path.join(WORK, "checks_strata.csv"), index=False)
print(strat.round(3).to_string())

# ---------------- 3. night-block bootstrap of RMSE differences ----------------
groups = pd.Series(np.arange(len(ev)), index=night).groupby(level=0).indices
keys = list(groups)
pairs = [("Proposed law", k) for k in B] + [("Retrieval", "Swinbank + CD"), ("Retrieval", "Brunt + CD"),
                                             ("Retrieval", "Dilley-O'Brien + CD"), ("Proposed law", "Retrieval")]
NB = 2000
boot_idx = [np.concatenate([groups[keys[i]] for i in rng.choice(len(keys), len(keys), replace=True)]) for _ in range(NB)]
rows = []
for refn, lab in (("ref", "ERA5"), ("cer", "CERES")):
    r_ = ev[refn].values
    ok = np.isfinite(r_)
    for a, b in pairs:
        def drmse(ix):
            ix = ix[ok[ix]]
            return np.sqrt(np.mean((EST[a][ix] - r_[ix]) ** 2)) - np.sqrt(np.mean((EST[b][ix] - r_[ix]) ** 2))
        full = drmse(np.arange(len(ev)))
        bs = np.array([drmse(ix) for ix in boot_idx])
        lo, hi = np.percentile(bs, [5, 95])
        rows.append({"reference": lab, "A": a, "B": b, "dRMSE": full, "q05": lo, "q95": hi, "P(A better)": float(np.mean(bs < 0)),
                     "dRMSE_Wm2_approx": full * float(np.mean(LW))})
boot = pd.DataFrame(rows)
boot.to_csv(os.path.join(WORK, "checks_bootstrap.csv"), index=False)
print(boot.round(4).to_string())
out["n_nights_bootstrap"] = len(keys)

# ---------------- 4. one-step-ahead prediction of module temperature ----------------
S = load_segments()
lt5 = S.index + pd.Timedelta(hours=7)
test5 = np.asarray(lt5 >= "2025-09-01")
pre = json.load(open(os.path.join(WORK, "stats_preprocess.json")))
Fs = (1 + np.cos(np.radians(pre["tilt_fit"]))) / 2
qT = json.load(open(os.path.join(WORK, "stats_ekf_fwd.json")))["qT"]
f = {c: jnp.asarray(S[c].values) for c in ["Ta", "v", "Td", "p"]}
y = jnp.asarray(S["Tm"].values)
reg = S["regime"].values.astype(int)
rs = jnp.asarray(S["reset"].values)
th = {k: jnp.asarray(pm[k]) for k in ["eps_m", "C", "a_h", "b_h", "n_h", "p", "kappa", "delta_s", "a_r", "b_r", "c_m", "f_dew"]}
eps0 = M.eps_allsky(jnp.asarray(S["w"].values), M.n_eff(jnp.asarray(S["N"].values), jnp.asarray(S["lcc"].values), pm["c_m"]),
                    jnp.asarray(S["dTinv"].values), pm["a_r"][reg], pm["b_r"][reg], pm["p"], pm["kappa"])
R_OBS, P0_DE, S_ETA = 0.1 ** 2 / 12 + 0.02 ** 2, 0.04 ** 2, 0.01 / np.sqrt(12)


def trans(x, k):
    fk = {c: f[c][k] for c in f}

    def body(i, T):
        return T + 15.0 * M.tendency(T, eps0[k] + x[1], fk, th, Fs)
    return jnp.array([jax.lax.fori_loop(0, 20, body, x[0]), x[1]])


jac = jax.jacfwd(trans)


@jax.jit
def onestep():
    Q = jnp.diag(jnp.array([qT, S_ETA ** 2]))

    def fstep(carry, k):
        xf, Pf = carry
        Fk = jac(xf, k - 1)
        x0 = jnp.array([jnp.nan_to_num(y[k], nan=f["Ta"][k]), 0.0])
        xp = jnp.where(rs[k], x0, trans(xf, k - 1))
        Pp = jnp.where(rs[k], jnp.diag(jnp.array([R_OBS, P0_DE])), Fk @ Pf @ Fk.T + Q)
        has = ~jnp.isnan(y[k])
        Kg = Pp[:, 0] / (Pp[0, 0] + R_OBS)
        xu = jnp.where(has, xp + Kg * jnp.nan_to_num(y[k] - xp[0]), xp)
        Pu = jnp.where(has, Pp - jnp.outer(Kg, Pp[0, :]), Pp)
        # law without residual, started from the previous observation
        law1 = trans(jnp.array([jnp.nan_to_num(y[k - 1], nan=xf[0]), 0.0]), k - 1)[0]
        return (xu, Pu), (xp[0], law1)
    _, (xp, law1) = jax.lax.scan(fstep, (jnp.array([y[0], 0.0]), jnp.diag(jnp.array([R_OBS, P0_DE]))), jnp.arange(len(y)))
    return xp, law1


xp, law1 = (np.asarray(a) for a in onestep())
yo = S["Tm"].values
prev = np.r_[np.nan, yo[:-1]]
m = test5 & ~S["reset"].values & np.isfinite(yo) & np.isfinite(prev)
rm_ = lambda p: float(np.sqrt(np.mean((p[m] - yo[m]) ** 2)))
out["one_step_5min"] = {"n": int(m.sum()), "EKF_RMSE_K": rm_(xp), "law_no_residual_RMSE_K": rm_(law1), "persistence_RMSE_K": rm_(prev)}

# ---------------- 5. open-loop module temperature: night-block intervals of RMSE differences ----------------
y_f = jnp.asarray(S["Tm"].interpolate(limit_direction="both").values)
th_ol = {k: th[k] for k in ["eps_m", "C", "a_h", "b_h", "n_h", "delta_s", "f_dew"]}


@jax.jit
def open_loop(eps):
    def step(T, k):
        fk = {c: f[c][k] for c in f}
        Tn = T
        for _ in range(20):
            Tn = Tn + 15.0 * M.tendency(Tn, eps[k], fk, th_ol, Fs)
        Tn = jnp.where(rs[k + 1], y_f[k + 1], Tn)
        return Tn, Tn
    _, o = jax.lax.scan(step, y_f[0], jnp.arange(len(eps) - 1))
    return jnp.concatenate([y_f[:1], o])


he5 = S.index.ceil("1h")
Ta5 = S["Ta"].values + 273.15
eps_era5 = (hr["strd"] / (SIGMA * (hr["Ta"] + 273.15) ** 4)).reindex(he5).values
N5 = np.clip(S["N"].values, 0, 1)
inputs = {"Proposed law": np.asarray(eps0), "ERA5 longwave": eps_era5, "Swinbank + CD": N5 + (1 - N5) * 9.365e-6 * Ta5 ** 2}
sims = {k: np.asarray(open_loop(jnp.asarray(np.nan_to_num(v, nan=np.nanmean(v))))) for k, v in inputs.items()}
mo = test5 & ~S["reset"].values & np.isfinite(yo)
night5 = (S.index + pd.Timedelta(hours=7) - pd.Timedelta(hours=12)).normalize()
ix_n = pd.Series(np.flatnonzero(mo), index=night5[mo]).groupby(level=0).indices
kn = list(ix_n)
pos = np.flatnonzero(mo)
sq = {k: (v - yo) ** 2 for k, v in sims.items()}
rows = []
for a, b in [("Proposed law", "ERA5 longwave"), ("Proposed law", "Swinbank + CD"), ("ERA5 longwave", "Swinbank + CD")]:
    full = np.sqrt(sq[a][mo].mean()) - np.sqrt(sq[b][mo].mean())
    bs = []
    for _ in range(1000):
        sel_ = pos[np.concatenate([ix_n[kn[i]] for i in rng.choice(len(kn), len(kn))])]
        bs.append(np.sqrt(sq[a][sel_].mean()) - np.sqrt(sq[b][sel_].mean()))
    rows.append({"A": a, "B": b, "RMSE_A_K": float(np.sqrt(sq[a][mo].mean())), "RMSE_B_K": float(np.sqrt(sq[b][mo].mean())),
                 "dRMSE_K": float(full), "q05": float(np.percentile(bs, 5)), "q95": float(np.percentile(bs, 95)),
                 "P(A better)": float(np.mean(np.array(bs) < 0))})
ol = pd.DataFrame(rows)
ol.to_csv(os.path.join(WORK, "checks_openloop.csv"), index=False)
print(ol.round(3).to_string())
out["open_loop_nights"] = len(kn)
json.dump(out, open(os.path.join(WORK, "stats_checks.json"), "w"), indent=1)
print(json.dumps(out, indent=1))
