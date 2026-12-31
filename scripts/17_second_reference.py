"""Second, independent reference (CERES SYN1deg via NASA POWER).

1. Site, hold-out year: all models against CERES as well as ERA5; hourly and nightly means.
2. Triple collocation (ERA5, CERES, retrieval/law): error SD of each estimate without
   assuming any of them is the truth; 90% intervals from a night-block bootstrap.
3. National transfer: the calibrated law at eight ERA5 cells across Thailand (2023-2025)
   against CERES, with the benchmarks driven by the same ERA5 inputs."""
import json
import os

import numpy as np
import pandas as pd
import xarray as xr

from ceres import aligned
from common import DATA, SIGMA, WORK, esat

rng = np.random.default_rng(1)
era = pd.read_pickle(os.path.join(WORK, "era5_site_hourly.pkl"))
ev = pd.read_pickle(os.path.join(WORK, "hourly_eval_fwd.pkl"))
hr = pd.read_pickle(os.path.join(WORK, "hourly.pkl"))
cer = aligned("site", era["strd"])
ev = ev[ev["sel"]].copy()
TaK = hr.loc[ev.index, "Ta"].values + 273.15
ev["cer"] = cer["lw"].reindex(ev.index).values / (SIGMA * TaK ** 4)
ev = ev.dropna(subset=["cer"])
night = (ev.index + pd.Timedelta(hours=7) - pd.Timedelta(hours=12)).normalize()
out = {"n_hours": int(len(ev)), "n_nights": int(night.nunique())}


def met(p, r):
    d = p - r
    return {"MBE": float(d.mean()), "RMSE": float(np.sqrt((d ** 2).mean())), "r": float(np.corrcoef(p, r)[0, 1])}


rows = []
for col, name in [("ret", "State-space retrieval"), ("law", "Proposed law"), ("best", "Best benchmark (Swinbank + CD)"),
                  ("ref", "ERA5")]:
    a = met(ev[col].values, ev["cer"].values)
    b = met(ev[col].values, ev["ref"].values) if col != "ref" else {"MBE": np.nan, "RMSE": np.nan, "r": np.nan}
    nm = ev.groupby(night)[list(dict.fromkeys([col, "cer", "ref"]))].mean()
    c = met(nm[col].values, nm["cer"].values)
    d = met(nm[col].values, nm["ref"].values) if col != "ref" else {"MBE": np.nan, "RMSE": np.nan, "r": np.nan}
    rows.append({"estimate": name, "h_MBE_CERES": a["MBE"], "h_RMSE_CERES": a["RMSE"], "h_r_CERES": a["r"],
                 "h_RMSE_ERA5": b["RMSE"], "n_RMSE_CERES": c["RMSE"], "n_r_CERES": c["r"], "n_RMSE_ERA5": d["RMSE"],
                 "n_r_ERA5": d["r"]})
site = pd.DataFrame(rows)
site.to_csv(os.path.join(WORK, "second_reference_site.csv"), index=False)
print(site.round(3).to_string())


# ---------------- triple collocation ----------------
def tc(x, y, z):
    Q = np.cov(np.vstack([x, y, z]))
    ex = Q[0, 0] - Q[0, 1] * Q[0, 2] / Q[1, 2]
    ey = Q[1, 1] - Q[0, 1] * Q[1, 2] / Q[0, 2]
    ez = Q[2, 2] - Q[0, 2] * Q[1, 2] / Q[0, 1]
    return np.sqrt(np.clip([ex, ey, ez], 0, None))


tc_rows = []
groups = pd.Series(np.arange(len(ev)), index=night).groupby(level=0).indices
keys = list(groups)
for third, lab in [("ret", "retrieval"), ("law", "proposed law")]:
    for scale in ("hourly", "nightly"):
        if scale == "hourly":
            X = ev[["ref", "cer", third]].values
            est = tc(*X.T)
            boot = []
            for _ in range(500):
                pick = rng.choice(len(keys), len(keys), replace=True)
                idx = np.concatenate([groups[keys[i]] for i in pick])
                boot.append(tc(*X[idx].T))
        else:
            X = ev.groupby(night)[["ref", "cer", third]].mean().values
            est = tc(*X.T)
            boot = [tc(*X[rng.choice(len(X), len(X), replace=True)].T) for _ in range(500)]
        lo, hi = np.percentile(np.array(boot), [5, 95], axis=0)
        for i, src in enumerate(["ERA5", "CERES", lab]):
            tc_rows.append({"triplet": f"ERA5, CERES, {lab}", "scale": scale, "source": src, "error_sd": est[i],
                            "q05": lo[i], "q95": hi[i]})
tcd = pd.DataFrame(tc_rows)
tcd.to_csv(os.path.join(WORK, "triple_collocation.csv"), index=False)
print(tcd.round(4).to_string())

# ---------------- national transfer at eight cells ----------------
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
    arr = []
    for k in ym:
        da = xr.open_dataset(os.path.join(TH, var, f"era5_{var}_TH_{k}.nc"))[var].sel(latitude=la, longitude=lo, method="nearest")
        arr.append(da.to_series())
    return pd.concat(arr)


nat_rows = []
for name, (la, lo) in SITES.items():
    t2 = cell("2t", la, lo)
    d2 = cell("2d", la, lo) - 273.15
    tc_ = cell("tcc", la, lo)
    ilat, ilon = int(round((21 - la) / 0.25)), int(round((lo - 97) / 0.25))
    w = pd.Series(tcwv[tt.reindex(t2.index).values.astype(int), ilat, ilon], index=t2.index)
    c = aligned(name)["lw"].reindex(t2.index)
    # nocturnal hours: local 19-05 (sun well below the horizon at these latitudes)
    hloc = (t2.index.hour + 7) % 24
    m = ((hloc >= 20) | (hloc <= 4)) & c.notna().values
    T, Td, N, W = t2.values[m], d2.values[m], np.clip(tc_.values[m], 0, 1), w.values[m]
    r = reg_day.reindex((t2.index[m] + pd.Timedelta(hours=7)).normalize()).ffill().bfill().values.astype(int)
    dT = bi[0] + bi[1] * W + bi[2] * N + bi[3] * W * N
    lcc = np.minimum(np.clip(bl[0] + bl[1] * W + bl[2] * N + bl[3] * W * N, 0, None), N)
    Ne = lcc + pm["c_m"] * (N - lcc)
    ecl = 1 - (1 + W) * np.exp(-np.sqrt(np.clip(pm["a_r"][r] + pm["b_r"][r] * W, 1e-6, None)))
    Np = np.clip(Ne, 1e-6, 1) ** pm["p"]
    law = ecl * (1 - Np) + Np * (1 + pm["kappa"] * dT)
    ref = c.values[m] / (SIGMA * T ** 4)
    e = esat(Td)
    wp = 46.5 * e / T
    bench = {"Swinbank + CD": 9.365e-6 * T ** 2, "Brunt + CD": 0.52 + 0.065 * np.sqrt(e),
             "Prata + CD": 1 - (1 + wp) * np.exp(-np.sqrt(1.2 + 3 * wp))}
    row = {"site": name, "lat": la, "lon": lo, "n": int(m.sum())}
    a = met(law, ref)
    row.update(law_MBE=a["MBE"], law_RMSE=a["RMSE"], law_r=a["r"])
    for k, v in bench.items():
        b = met(N + (1 - N) * v, ref)
        row[f"{k}_RMSE"] = b["RMSE"]
        row[f"{k}_MBE"] = b["MBE"]
    nat_rows.append(row)
    print(name, {k: round(v, 3) if isinstance(v, float) else v for k, v in row.items()}, flush=True)
natd = pd.DataFrame(nat_rows)
natd.to_csv(os.path.join(WORK, "second_reference_national.csv"), index=False)
best_bench = natd[[c for c in natd.columns if c.endswith("+ CD_RMSE")]].min(axis=1)
out.update(national_law_better_than_best_bench=int((natd["law_RMSE"] < best_bench).sum()), national_sites=int(len(natd)),
           national_law_RMSE_range=[float(natd["law_RMSE"].min()), float(natd["law_RMSE"].max())],
           national_bench_RMSE_range=[float(best_bench.min()), float(best_bench.max())])
json.dump(out, open(os.path.join(WORK, "stats_second_reference.json"), "w"), indent=1)
print(out)
