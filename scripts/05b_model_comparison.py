"""Model comparison of the formulation steps (fit on Year 1, scored on Year 2).

Variants: M0 initial formulation -> M1 + back-sheet exchange -> M2 + effective cloud
fraction -> M3 + free condensation efficiency -> M4 + module-scale convection priors (final).
Likelihood values are not comparable across variants (the residual is scaled by a
variant-dependent conductance), so each variant is scored on what it predicts out of sample:
(i) module temperature on the hold-out year from forcing alone, (ii) sky emissivity against
ERA5 and against CERES, (iii) physical plausibility of the implied clear-sky emissivity."""
import json
import os

import numpyro

numpyro.set_host_device_count(4)
import jax
import jax.numpy as jnp
import numpy as np
import pandas as pd
from numpyro.diagnostics import summary
from numpyro.infer import MCMC, NUTS, init_to_value

from ceres import aligned
from common import SIGMA, WORK
from prep5 import load_segments
import model as M

VARIANTS = {
    "M0 initial formulation": {"back": False, "neff": False, "fdew": False, "prior": "halfnormal"},
    "M1 + back-sheet exchange": {"back": True, "neff": False, "fdew": False, "prior": "halfnormal"},
    "M2 + effective cloud fraction": {"back": True, "neff": True, "fdew": False, "prior": "halfnormal"},
    "M3 + condensation efficiency": {"back": True, "neff": True, "fdew": True, "prior": "halfnormal"},
    "M4 + module-scale priors (final)": {"back": True, "neff": True, "fdew": True, "prior": "faiman"},
    "M5 + residual state in Stage 1 (not adopted)": {"back": True, "neff": True, "fdew": True, "prior": "faiman", "resid": True},
}
OUT = os.path.join(WORK, "model_comparison.csv")
hr = pd.read_pickle(os.path.join(WORK, "hourly.pkl"))
era = pd.read_pickle(os.path.join(WORK, "era5_site_hourly.pkl"))
pre = json.load(open(os.path.join(WORK, "stats_preprocess.json")))
K = json.load(open(os.path.join(WORK, "stats_regimes.json")))["K"]
Fs = (1 + np.cos(np.radians(pre["tilt_fit"]))) / 2
lt = hr.index + pd.Timedelta(hours=7)
y1 = (lt < "2025-09-01") & hr["use"].values & hr["regime"].notna().values
y2 = (lt >= "2025-09-01") & hr["use"].values & hr["regime"].notna().values


def pack(df):
    return {"Tm": jnp.asarray(df["Tm"].values), "Ta": jnp.asarray(df["Ta"].values), "v": jnp.asarray(df["v"].values),
            "Td": jnp.asarray(df["Td"].values), "p": jnp.asarray(df["p"].values), "w": jnp.asarray(df["tcwv"].values),
            "N": jnp.asarray(df["tcc"].values), "lcc": jnp.asarray(df["lcc"].values),
            "dTinv": jnp.asarray(df["dTinv"].values), "dTdt": jnp.asarray(df["dTdt"].values),
            "regime": jnp.asarray(df["regime"].values.astype(int))} | M.resid_index(df.index)


d1 = pack(hr.loc[y1])
H2 = hr.loc[y2]
TaK = H2["Ta"].values + 273.15
ref_era = H2["strd"].values / (SIGMA * TaK ** 4)
cer = aligned("site", era["strd"]).reindex(H2.index)
ref_cer = cer["lw"].values / (SIGMA * TaK ** 4)

S = load_segments()
S = S[(S.index + pd.Timedelta(hours=7)) >= "2025-09-01"]
f5 = {c: jnp.asarray(S[c].values) for c in ["Ta", "v", "Td", "p"]}
rs = jnp.asarray(S["reset"].values)
y5 = jnp.asarray(S["Tm"].interpolate(limit_direction="both").values)
obs5 = S["Tm"].values
reg5 = S["regime"].values


def law(th, w, N, lcc, dT, reg, cfg):
    NN = M.n_eff(N, lcc, th["c_m"]) if cfg["neff"] else N
    return np.asarray(M.eps_allsky(w, NN, dT, th["a_r"][reg], th["b_r"][reg], th["p"], th["kappa"]))


def forward(th, eps):
    eps = jnp.asarray(eps)

    def step(T, k):
        fk = {c: f5[c][k] for c in f5}
        Tn = T
        for _ in range(20):
            Tn = Tn + 15.0 * M.tendency(Tn, eps[k], fk, th, Fs)
        Tn = jnp.where(rs[k + 1], y5[k + 1], Tn)
        return Tn, Tn
    _, out = jax.lax.scan(step, y5[0], jnp.arange(len(y5) - 1))
    return np.r_[float(y5[0]), np.asarray(out)]


def met(pred, ref):
    m = np.isfinite(pred) & np.isfinite(ref)
    dd = pred[m] - ref[m]
    return float(dd.mean()), float(np.sqrt((dd ** 2).mean()))


# variants already scored are kept (resume); the earlier label of M4 is updated
rows = []
if os.path.exists(OUT):
    old = pd.read_csv(OUT)
    rows = [r for r in old.to_dict(orient="records") if r["variant"] in VARIANTS]
done = {r["variant"] for r in rows}
for name, cfg in VARIANTS.items():
    if name in done:
        continue
    init = {"eps_m": 0.85, "C": 11.0, "a_h": 14.0 if cfg["prior"] == "faiman" else 8.0,
            "b_h": 6.8 if cfg["prior"] == "faiman" else 4.0, "n_h": 0.8, "mu_a": 1.2, "mu_b": 3.0, "tau_a": 0.2,
            "tau_b": 0.3, "za": jnp.zeros(K), "zb": jnp.zeros(K), "p": 1.5, "kappa": 0.0, "delta_s": 0.3, "sigma_y": 0.5}
    if cfg["neff"]:
        init["c_m"] = 0.5
    if cfg["fdew"]:
        init["f_dew"] = 0.5
    if cfg.get("resid"):
        init["z_de"] = jnp.zeros(len(d1["Tm"]))
    mc = MCMC(NUTS(M.model, target_accept_prob=0.95, init_strategy=init_to_value(values=init)), num_warmup=1000,
              num_samples=1000, num_chains=4, chain_method="parallel", progress_bar=False)
    mc.run(jax.random.PRNGKey(7), d1, K, Fs, cfg=cfg)
    sg = {k: v for k, v in mc.get_samples(group_by_chain=True).items() if k != "z_de"}
    sm = summary({k: np.asarray(v) for k, v in sg.items() if k not in ("za", "zb")})
    rhat = max(float(np.max(v["r_hat"])) for v in sm.values())
    div = int(np.asarray(mc.get_extra_fields()["diverging"]).sum())
    s = {k: np.asarray(v).reshape((-1,) + np.asarray(v).shape[2:]) for k, v in sg.items()}
    th = {k: np.mean(s[k], axis=0) for k in s}
    th.setdefault("c_m", None)
    th["f_dew"] = th.get("f_dew", 1.0)
    th["eps_b"] = M.EPS_B if cfg["back"] else 0.0
    reg2 = H2["regime"].values.astype(int)
    e_law = law(th, H2["tcwv"].values, H2["tcc"].values, H2["lcc"].values, H2["dTinv"].values, reg2, cfg)
    e5 = law(th, S["w"].values, S["N"].values, S["lcc"].values, S["dTinv"].values, reg5, cfg)
    thj = {k: jnp.asarray(th[k]) for k in ["eps_m", "C", "a_h", "b_h", "n_h", "delta_s", "f_dew", "eps_b"]}
    Tp = forward(thj, e5)
    mk = np.isfinite(obs5) & ~S["reset"].values
    eclr4 = float(np.mean(1 - 5 * np.exp(-np.sqrt(np.clip(th["a_r"] + th["b_r"] * 4.0, 1e-6, None)))))
    mbe_e, rmse_e = met(e_law, ref_era)
    mbe_c, rmse_c = met(e_law, ref_cer)
    rows.append({"variant": name, "max_rhat": rhat, "divergences": div, "sigma_y_K": float(th["sigma_y"]),
                 "Tm_forward_RMSE_K": float(np.sqrt(np.mean((Tp[mk] - obs5[mk]) ** 2))),
                 "Tm_forward_MBE_K": float(np.mean(Tp[mk] - obs5[mk])),
                 "eps_MBE_ERA5": mbe_e, "eps_RMSE_ERA5": rmse_e, "eps_MBE_CERES": mbe_c, "eps_RMSE_CERES": rmse_c,
                 "eps_clr_at_4cm": eclr4, "h_c_at_1ms": float(th["a_h"] + th["b_h"]), "delta_s_K": float(th["delta_s"]),
                 "f_dew": float(th["f_dew"]), "C_kJ": float(th["C"])})
    print(pd.DataFrame(rows).iloc[-1].to_string(), "\n", flush=True)
    pd.DataFrame(rows).to_csv(OUT, index=False)
res = pd.DataFrame(rows).set_index("variant").loc[list(VARIANTS)].reset_index()
res.to_csv(OUT, index=False)
# reference value: ERA5 clear-sky emissivity on clear test hours with tcwv near 4 cm
c4 = (H2["tcc"] < 0.1) & H2["tcwv"].between(3.5, 4.5)
json.dump({"era5_clr_eps_at_4cm": float((H2.loc[c4, "strdc"] / (SIGMA * (H2.loc[c4, "Ta"] + 273.15) ** 4)).median()),
           "n_clear_4cm": int(c4.sum())}, open(os.path.join(WORK, "stats_model_comparison.json"), "w"), indent=1)
print(res.round(3).to_string())
