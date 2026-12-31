"""Third reference: MERRA-2 surface downwelling longwave (LWGAB / EMIS), independent of ERA5 in model, assimilation
and cloud scheme.

1. Site, hold-out year: all estimates against MERRA-2 (emissivity and W m-2), night-block bootstrap of RMSE differences.
2. Extended collocation with four estimates (ERA5, CERES, MERRA-2 and the law or the retrieval). The errors of CERES and
   MERRA-2 are taken as independent of the others; the error covariance between ERA5 and the law (or retrieval), which
   shares ERA5 inputs, is estimated rather than assumed zero.
3. National transfer: the law and the benchmarks at the nine cells of 17_second_reference.py against MERRA-2 (2023-2025).
Outputs: work/merra2_site.csv, merra2_collocation.csv, merra2_national.csv, stats_merra2.json."""
import glob
import json
import os

import numpy as np
import pandas as pd
import xarray as xr

from ceres import aligned
from common import DATA, SIGMA, WORK, esat

rng = np.random.default_rng(24)
files = sorted(glob.glob(os.path.join(WORK, "merra2", "m2rad_*.nc4")))
parts = []
for fn in files:
    with xr.open_dataset(fn) as d:
        parts.append((d["LWGAB"] / d["EMIS"]).load())
lw = xr.concat(parts, dim="time")
lw["time"] = pd.DatetimeIndex(lw["time"].values) + pd.Timedelta(minutes=30)     # hour-centred -> hour-ending (ERA5)
out = {"n_days": len(files), "first": str(lw.time.values[0])[:13], "last": str(lw.time.values[-1])[:13]}


def series(la, lo):
    return lw.sel(lat=la, lon=lo, method="nearest").to_series()


def met(p, r, L=None):
    m = np.isfinite(p) & np.isfinite(r)
    d = p[m] - r[m]
    o = {"n": int(m.sum()), "MBE": float(d.mean()), "RMSE": float(np.sqrt((d ** 2).mean())), "r": float(np.corrcoef(p[m], r[m])[0, 1])}
    if L is not None:
        o["RMSE_Wm2"] = float(np.sqrt(((d * L[m]) ** 2).mean()))
    return o


# ---------------- 1. site, hold-out year ----------------
ev = pd.read_pickle(os.path.join(WORK, "hourly_eval_fwd.pkl"))
ev = ev[ev["sel"]].copy()
hr = pd.read_pickle(os.path.join(WORK, "hourly.pkl"))
H = hr.loc[ev.index]
TaK = H["Ta"].values + 273.15
L = SIGMA * TaK ** 4
ev["cer"] = aligned("site")["lw"].reindex(ev.index).values / L
ev["m2"] = series(20.0, 100.0).reindex(ev.index).values / L
e = esat(H["Td"].values)
N = np.clip(H["tcc"].values, 0, 1)
w = 46.5 * e / TaK
B = {"Brunt + CD": 0.52 + 0.065 * np.sqrt(e), "Swinbank + CD": 9.365e-6 * TaK ** 2,
     "Idso-Jackson + CD": 1 - 0.261 * np.exp(-7.77e-4 * (273.0 - TaK) ** 2), "Brutsaert + CD": 1.24 * (e / TaK) ** (1 / 7),
     "Prata + CD": 1 - (1 + w) * np.exp(-np.sqrt(1.2 + 3.0 * w)),
     "Dilley-O'Brien + CD": (59.38 + 113.7 * (TaK / 273.16) ** 6 + 96.96 * np.sqrt(465 * e / TaK / 25)) / L}
EST = {"Retrieval": ev["ret"].values, "Proposed law": ev["law"].values, "ERA5": ev["ref"].values, "CERES": ev["cer"].values} | \
      {k: N + (1 - N) * v for k, v in B.items()}
rows = [{"estimate": k} | met(v, ev["m2"].values, L) for k, v in EST.items()]
site = pd.DataFrame(rows)
site.to_csv(os.path.join(WORK, "merra2_site.csv"), index=False)
print(site.round(4).to_string())
night = (ev.index + pd.Timedelta(hours=7) - pd.Timedelta(hours=12)).normalize()
groups = pd.Series(np.arange(len(ev)), index=night).groupby(level=0).indices
keys = list(groups)
boots = [np.concatenate([groups[keys[i]] for i in rng.choice(len(keys), len(keys))]) for _ in range(2000)]
r_ = ev["m2"].values
ok = np.isfinite(r_)
bench_best = min(B, key=lambda k: met(EST[k], r_)["RMSE"])
brow = []
for a, b in [("Proposed law", bench_best), ("Retrieval", bench_best), ("Proposed law", "Retrieval")]:
    def drm(ix):
        ix = ix[ok[ix]]
        return np.sqrt(np.mean((EST[a][ix] - r_[ix]) ** 2)) - np.sqrt(np.mean((EST[b][ix] - r_[ix]) ** 2))
    bs = np.array([drm(ix) for ix in boots])
    brow.append({"A": a, "B": b, "dRMSE": drm(np.arange(len(ev))), "q05": float(np.percentile(bs, 5)),
                 "q95": float(np.percentile(bs, 95)), "P(A better)": float(np.mean(bs < 0))})
out["bootstrap"] = brow
out["best_benchmark_vs_merra2"] = bench_best


# ---------------- 2. extended collocation (four estimates) ----------------
def ec(X):
    """X columns: ERA5, CERES, MERRA-2, Z (law or retrieval). Errors of CERES and MERRA-2 independent of all others;
    the ERA5-Z error covariance is estimated. Returns error SDs and the ERA5-Z error correlation."""
    Q = np.cov(X.T)
    E, C, Mm, Z = 0, 1, 2, 3
    s2 = {"ERA5": Q[E, E] - Q[E, C] * Q[E, Mm] / Q[C, Mm], "CERES": Q[C, C] - Q[C, E] * Q[C, Mm] / Q[E, Mm],
          "MERRA-2": Q[Mm, Mm] - Q[Mm, E] * Q[Mm, C] / Q[E, C], "Z": Q[Z, Z] - Q[Z, C] * Q[Z, Mm] / Q[C, Mm]}
    sig_EZ = Q[E, Z] - 0.5 * (Q[E, C] * Q[Z, Mm] + Q[E, Mm] * Q[Z, C]) / Q[C, Mm]
    sd = {k: float(np.sqrt(max(v, 0))) for k, v in s2.items()}
    rho = sig_EZ / (sd["ERA5"] * sd["Z"]) if sd["ERA5"] * sd["Z"] > 0 else np.nan
    # triple collocation of (ERA5, CERES, Z) for comparison: what independence would have implied
    tcZ = Q[Z, Z] - Q[Z, E] * Q[Z, C] / Q[E, C]
    return sd | {"rho_ERA5_Z": float(rho), "Z_tc_assuming_independence": float(np.sqrt(max(tcZ, 0)))}


crow = []
for z, lab in [("law", "Proposed law"), ("ret", "Retrieval")]:
    X = ev[["ref", "cer", "m2", z]].dropna()
    idx = pd.Series(np.arange(len(X)), index=(X.index + pd.Timedelta(hours=7) - pd.Timedelta(hours=12)).normalize())
    g = idx.groupby(level=0).indices
    kk = list(g)
    est = ec(X.values)
    bs = [ec(X.values[np.concatenate([g[kk[i]] for i in rng.choice(len(kk), len(kk))])]) for _ in range(1000)]
    for k, v in est.items():
        vals = np.array([b[k] for b in bs])
        crow.append({"Z": lab, "quantity": k.replace("Z", lab) if k == "Z" else k, "value": v,
                     "q05": float(np.nanpercentile(vals, 5)), "q95": float(np.nanpercentile(vals, 95)), "n": len(X)})
coll = pd.DataFrame(crow)
coll.to_csv(os.path.join(WORK, "merra2_collocation.csv"), index=False)
print(coll.round(4).to_string())

# ---------------- 3. national transfer against MERRA-2 ----------------
TH = os.path.join(DATA, "ERA5_SingleLevels_Hourly_2021_2025-20261016T062349Z-1-001", "ERA5_SingleLevels_Hourly_2021_2025")
post = dict(np.load(os.path.join(WORK, "posterior_fwd.npz")))
pm = {k: np.mean(post[k], axis=0) for k in ["p", "kappa", "a_r", "b_r", "c_m"]}
nat = json.load(open(os.path.join(WORK, "stats_national.json")))
bi, bl = np.array(nat["beta_inv"]), np.array(nat["beta_lcc"])
reg_day = pd.read_pickle(os.path.join(WORK, "regimes_daily.pkl"))["regime"]
tcwv = np.load(os.path.join(WORK, "tcwv_TH.npy"), mmap_mode="r")
tt = pd.Series(np.arange(len(np.load(os.path.join(WORK, "tcwv_TH_time.npy")))),
               index=pd.DatetimeIndex(np.load(os.path.join(WORK, "tcwv_TH_time.npy"))))
SITES = {"site": (20.0, 100.0), "MaeHongSon": (19.30, 97.97), "Phitsanulok": (16.82, 100.26), "KhonKaen": (16.43, 102.83),
         "Ubon": (15.25, 104.85), "Bangkok": (13.75, 100.50), "Chumphon": (10.50, 99.18), "Phuket": (7.88, 98.39),
         "HatYai": (7.00, 100.47)}
ym = [f"{y}{m:02d}" for y in (2023, 2024, 2025) for m in range(1, 13)]


def cell(var, la, lo):
    return pd.concat([xr.open_dataset(os.path.join(TH, var, f"era5_{var}_TH_{k}.nc"))[var]
                      .sel(latitude=la, longitude=lo, method="nearest").to_series() for k in ym])


nrow = []
for name, (la, lo) in SITES.items():
    t2, d2, tc_ = cell("2t", la, lo), cell("2d", la, lo) - 273.15, cell("tcc", la, lo)
    ilat, ilon = int(round((21 - la) / 0.25)), int(round((lo - 97) / 0.25))
    W = pd.Series(tcwv[tt.reindex(t2.index).values.astype(int), ilat, ilon], index=t2.index)
    ref = series(la, lo).reindex(t2.index)
    hloc = (t2.index.hour + 7) % 24
    m = ((hloc >= 20) | (hloc <= 4)) & ref.notna().values
    T, Td, Nn, Wv = t2.values[m], d2.values[m], np.clip(tc_.values[m], 0, 1), W.values[m]
    r = reg_day.reindex((t2.index[m] + pd.Timedelta(hours=7)).normalize()).ffill().bfill().values.astype(int)
    dT = bi[0] + bi[1] * Wv + bi[2] * Nn + bi[3] * Wv * Nn
    lcc = np.minimum(np.clip(bl[0] + bl[1] * Wv + bl[2] * Nn + bl[3] * Wv * Nn, 0, None), Nn)
    Ne = lcc + pm["c_m"] * (Nn - lcc)
    ecl = 1 - (1 + Wv) * np.exp(-np.sqrt(np.clip(pm["a_r"][r] + pm["b_r"][r] * Wv, 1e-6, None)))
    Np = np.clip(Ne, 1e-6, 1) ** pm["p"]
    law = ecl * (1 - Np) + Np * (1 + pm["kappa"] * dT)
    epsr = ref.values[m] / (SIGMA * T ** 4)
    ee = esat(Td)
    wp = 46.5 * ee / T
    bench = {"Swinbank + CD": 9.365e-6 * T ** 2, "Brunt + CD": 0.52 + 0.065 * np.sqrt(ee),
             "Prata + CD": 1 - (1 + wp) * np.exp(-np.sqrt(1.2 + 3 * wp))}
    a = met(law, epsr)
    row = {"site": name, "lat": la, "lon": lo, "n": int(m.sum()), "law_MBE": a["MBE"], "law_RMSE": a["RMSE"]}
    for k, v in bench.items():
        row[f"{k}_RMSE"] = met(Nn + (1 - Nn) * v, epsr)["RMSE"]
    nrow.append(row)
    print(name, {k: round(v, 3) if isinstance(v, float) else v for k, v in row.items()}, flush=True)
natd = pd.DataFrame(nrow)
natd.to_csv(os.path.join(WORK, "merra2_national.csv"), index=False)
bb = natd[[c for c in natd.columns if c.endswith("+ CD_RMSE")]].min(axis=1)
out.update(national_law_better=int((natd["law_RMSE"] < bb).sum()), national_sites=int(len(natd)),
           national_law_RMSE_range=[float(natd["law_RMSE"].min()), float(natd["law_RMSE"].max())],
           national_bench_RMSE_range=[float(bb.min()), float(bb.max())])
json.dump(out, open(os.path.join(WORK, "stats_merra2.json"), "w"), indent=1)
print(json.dumps(out, indent=1))
