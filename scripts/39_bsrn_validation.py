"""External ground-based check of the frozen pooled law against BSRN pyrgeometer data (second and third revisions).

Stations and months are those downloaded from PANGAEA (BSRN basic radiation, 1-min, UTC): Darwin (DAR, 2005-04), Ishigakijima
(ISH, 2024-07 and 2026-09) and Cocos Island (COC, 2004-10 to 2020-05 and 2025-06). No parameter is refitted to these data.

Quality control of 1-min LWD (Long and Shi, 2008): physically possible 40-700 W m-2, extremely rare 60-500 W m-2, and, at hourly
level, the comparison limits 0.4 sigma Ta^4 < LWD < sigma Ta^4 + 25 W m-2. PANGAEA files carry no BSRN flags. Counts before and
after each step and the DOI of every monthly file are written to bsrn_files.csv.

Inputs per hour. LWD and, where recorded (DAR, ISH), 2-m air temperature and relative humidity are averaged over 60 min (at least
50 valid minutes). The window is centred on the ERA5 hour (main analysis) or shifted by -30 / +30 min (sensitivity, not used to
choose the main window). ERA5 fields (models=era5, explicitly) come from the Open-Meteo archive at the nearest 0.25 deg cell,
in UTC: instantaneous tcwv, total and low cloud, 2-m temperature and dew point at the hour; precipitation is the sum over the
preceding hour (mm). Only the public station coordinates are sent. At Cocos Island, whose files contain no air temperature,
ERA5 2-m temperature and dew point are used. Night: solar zenith angle > 100 deg at the hour (pvlib, UTC). Rain screen: ERA5
precipitation > 0.1 mm in the hour or the two hours before.

Estimates. (1) The pooled law (one clear-sky term, posterior_fwd_pooled.npz; the regimes are defined on the Thai circulation),
with the inversion index from its site regression on (tcwv, tcc); median over 400 posterior draws. (2) The six classical
formulas of Table 2 with the CD correction (published coefficients). (3) The same refitted to ERA5 at the site (Year 1) with a
fitted cloud exponent (reference-trained, coefficients from 38_fair_benchmark.py). (4) The same clear-sky formulas with the
law's PV-calibrated cloud and inversion treatment (pooled posterior means). (5) CERES SYN1deg all-sky downwelling longwave
from NASA POWER (gridded product used directly; POWER hours are labelled by their start, so the value centred on hour t is the
mean of the hours labelled t-1 and t). (6) ERA5 downwelling longwave (strd) from the CDS point time series (39b_era5_strd_timeseries.py; accumulated
over the hour ending at the stamp, so the value centred on hour t is the mean of the hours ending t and t+1), used directly.
Direct products are scored with the law on the same hours.
Uncertainty envelopes, all for the observed emissivity: pooled law, 90% interval of its coefficients; four-regime law, 90%
coefficient interval united over the four regimes; four-regime law at the posterior means, range over regimes; and the sampled
identified-set envelope, the range over the coefficients profiled at every sampled member of the likelihood set and at its two
optimised ends, and the posterior means, each with all four regimes (a representative envelope, not the full extrema).

Metrics. RMSE and MBE in W m-2 (primary; L_pred = eps sigma Ta^4) and in emissivity (secondary), by station and sky class, and
station-balanced (mean over stations); 90% intervals from resampling nights within each station (B = 1000). Cooling-area error:
mean observed over mean predicted cooling potential sigma Ta^4 - L, minus 1 (positive: the design would be too large).
Mean absolute cooling-area error over stations (signed means can hide compensating errors).
Sensitivity: Ta shifted by ±0.2, ±0.5, ±1 and ±2 K (all inputs and the observed emissivity), and the window shifts.
Outputs (work/): bsrn_metrics.csv, bsrn_coverage.csv, bsrn_bootstrap.csv, bsrn_sensitivity.csv, bsrn_files.csv,
bsrn_validation.json, and bsrn_hourly.csv (BSRN-derived, not redistributed)."""
import glob
import json
import os
import re
import time
import urllib.request

import numpy as np
import pandas as pd
import pvlib

from bench_forms import FORMS, allsky
from common import SIGMA, WORK, esat
from idset_core import keys, law, n1, profile, psi0

BS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "Data")        # BSRN files from PANGAEA
OM = os.path.join(BS, "open_meteo_era5")
PW = os.path.join(BS, "power_bsrn")
for d_ in (OM, PW):
    os.makedirs(d_, exist_ok=True)
STN = {"DAR": {"name": "Darwin", "lat": -12.425, "lon": 130.891, "elev": 30.0,
               "files": [os.path.join(BS, "DAR_radiation_2005-04.tab")]},
       "ISH": {"name": "Ishigakijima", "lat": 24.3367, "lon": 124.1644, "elev": 5.7,
               "files": [os.path.join(BS, "ISH_radiation_2024-07.tab"), os.path.join(BS, "ISH_radiation_2026-09.tab")]},
       "COC": {"name": "Cocos Island", "lat": -12.193, "lon": 96.835, "elev": 6.0,
               "files": sorted(glob.glob(os.path.join(BS, "COC_basic_rad_2004-10_et_seq", "datasets", "COC_radiation_*.tab")))}}
VARS = ["temperature_2m", "dew_point_2m", "cloud_cover", "cloud_cover_low", "precipitation", "total_column_integrated_water_vapour"]
UA = {"User-Agent": "data-check/1.0"}
prov = []


def read_tab(f, code):
    with open(f, encoding="utf-8") as fh:
        head = []
        for i, line in enumerate(fh):
            head.append(line)
            if line.startswith("*/"):
                break
    doi = re.search(r"https://doi.org/(10\.\S+?),?\s", "".join(head))
    d = pd.read_csv(f, sep="\t", skiprows=i + 1, low_memory=False)
    d.index = pd.to_datetime(d["Date/Time"])
    rec = {"site": code, "file": os.path.basename(f), "doi": doi.group(1) if doi else "", "minutes": int(len(d))}
    if "LWD [W/m**2]" not in d:                                            # two Cocos months carry no longwave column
        prov.append({**rec, "lwd_present": False})
        return None
    out = pd.DataFrame({"LWD": pd.to_numeric(d["LWD [W/m**2]"], errors="coerce")}, index=d.index)
    for c, n in (("T2 [°C]", "T2"), ("RH [%]", "RH")):
        out[n] = pd.to_numeric(d[c], errors="coerce") if c in d else np.nan
    rec["lwd_valid"] = int(out["LWD"].notna().sum())
    out.loc[(out["LWD"] < 40) | (out["LWD"] > 700), "LWD"] = np.nan             # physically possible
    rec["after_physically_possible"] = int(out["LWD"].notna().sum())
    out.loc[(out["LWD"] < 60) | (out["LWD"] > 500), "LWD"] = np.nan             # extremely rare
    rec["after_extremely_rare"] = int(out["LWD"].notna().sum())
    out.loc[(out["T2"] < -10) | (out["T2"] > 45), "T2"] = np.nan
    out.loc[(out["RH"] < 5) | (out["RH"] > 100.5), "RH"] = np.nan
    prov.append({**rec, "lwd_present": True})
    return out


def hourly(m, shift_min=0):
    """60-min means centred on hour + shift_min, labelled by the hour; at least 50 valid minutes."""
    key = (m.index + pd.Timedelta(minutes=30 - shift_min)).floor("h")
    g = m.groupby(key)
    h = g.mean()
    h.loc[g["LWD"].count() < 50, "LWD"] = np.nan
    h.loc[g["T2"].count() < 50, ["T2", "RH"]] = np.nan
    return h


def fetch(url, f):
    if not os.path.exists(f):
        for k in range(3):
            try:
                with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=300) as r:
                    open(f, "wb").write(r.read())
                break
            except Exception as e:                                      # noqa: BLE001  retry on network errors
                print("retry", k, e, flush=True)
                time.sleep(10)
        time.sleep(2)
    return json.load(open(f)) if os.path.exists(f) else None


def era5(code, s, years):
    frames = []
    for y in years:
        end = min(pd.Timestamp(f"{y}-12-31"), pd.Timestamp.now().normalize() - pd.Timedelta(days=10))
        j = fetch(f"https://archive-api.open-meteo.com/v1/archive?latitude={s['lat']}&longitude={s['lon']}&start_date={y}-01-01"
                  f"&end_date={end:%Y-%m-%d}&hourly={','.join(VARS)}&models=era5&timezone=GMT", os.path.join(OM, f"{code}_{y}.json"))
        frames.append(pd.DataFrame(j["hourly"]).assign(time=lambda d: pd.to_datetime(d["time"])).set_index("time"))
    e = pd.concat(frames)
    e.attrs["grid"] = (j["latitude"], j["longitude"], j["elevation"])
    return e


def ceres(code, s, years):
    parts = []
    for y in years:
        end = min(pd.Timestamp(f"{y}-12-31"), pd.Timestamp.now().normalize() - pd.Timedelta(days=10))
        j = fetch(f"https://power.larc.nasa.gov/api/temporal/hourly/point?parameters=ALLSKY_SFC_LW_DWN&community=RE"
                  f"&longitude={s['lon']}&latitude={s['lat']}&start={y}0101&end={end:%Y%m%d}&format=JSON&time-standard=UTC",
                  os.path.join(PW, f"{code}_{y}.json"))
        if j is None or "properties" not in j:
            print("no CERES for", code, y, flush=True)
            continue
        v = pd.Series(j["properties"]["parameter"]["ALLSKY_SFC_LW_DWN"])
        v.index = pd.to_datetime(v.index, format="%Y%m%d%H")
        parts.append(v.replace(-999.0, np.nan))
    if not parts:
        return pd.Series(dtype=float)
    v = pd.concat(parts).sort_index()
    v = v[~v.index.duplicated()]
    return (v + v.shift(1, freq="h").reindex(v.index)) / 2                # centred on the hour: labels t-1 and t


def era5_lw(code):
    """ERA5 strd from the CDS point time series (39b_era5_strd_timeseries.py), W m-2 centred on the hour; empty if absent."""
    parts = []
    for f in sorted(glob.glob(os.path.join(BS, "era5_strd_ts", code, "*.csv"))):
        d = pd.read_csv(f, parse_dates=["valid_time"])
        GRID_LW[code] = (float(d["latitude"].iloc[0]), float(d["longitude"].iloc[0]))
        parts.append(pd.Series(d["strd"].values / 3600.0, index=d["valid_time"]))       # J m-2 per hour -> W m-2
    if not parts:
        return pd.Series(dtype=float)
    v = pd.concat(parts).sort_index()
    v = v[~v.index.duplicated()]
    return (v + v.shift(-1, freq="h").reindex(v.index)) / 2               # hour ending t and hour ending t+1: centred on t


# ---------------------------------------------------------------- fixed model inputs
nat = json.load(open(os.path.join(WORK, "stats_national.json")))
bi = np.array(nat["beta_inv"])
pp = dict(np.load(os.path.join(WORK, "posterior_fwd_pooled.npz")))
pf = dict(np.load(os.path.join(WORK, "posterior_fwd.npz")))
rng = np.random.default_rng(39)
dr = rng.choice(len(pp["p"]), 400, replace=False)
dr4 = rng.choice(len(pf["p"]), 400, replace=False)
ppm = {k: float(np.mean(pp[k])) for k in ("p", "kappa", "c_m")}
PS = json.load(open(os.path.join(WORK, "profile_summary.json")))
PT = pd.read_csv(os.path.join(WORK, "profile_theta.csv"))
SSR = n1 * PT["profile_rmse_K"].values ** 2
mem = np.where(SSR <= SSR.min() + PS["delta_ssr_lik"])[0]
PSI = {"posterior means": psi0}
for i in mem:
    PSI[f"member {i}"] = profile(PT.loc[i, keys].values.astype(float))[1]
for nm in ("lo", "hi"):
    th = np.array([PS["optimised_bounds"]["likelihood"][nm]["theta"][k] for k in keys])
    PSI[f"likelihood set, {nm} end"] = profile(th)[1]
FB = pd.read_csv(os.path.join(WORK, "fair_benchmark.csv"))
REFIT = {r["estimate"]: [float(x) for x in r["coefficients"].split(";")] for _, r in FB.iterrows()
         if r["variant"] == "refitted to ERA5 (Year 1), CD, p fitted"}


def predict(H):
    """All estimates of the hourly emissivity for a frame of joined hours."""
    TaK = H["Ta"].values + 273.15
    w = H["total_column_integrated_water_vapour"].values / 10.0                  # kg m-2 -> cm
    N = np.clip(H["cloud_cover"].values / 100, 0, 1)
    lcc = np.minimum(np.clip(H["cloud_cover_low"].values / 100, 0, 1), N)
    D = {"tcwv": w, "tcc": N, "lcc": lcc, "dTinv": bi[0] + bi[1] * w + bi[2] * N + bi[3] * w * N}
    reg = lambda r: D | {"reg": np.full(len(H), r)}
    P = {}
    E = np.array([law(np.r_[[pp["a_r"][j, 0]] * 4, [pp["b_r"][j, 0]] * 4, pp["p"][j], pp["kappa"][j], pp["c_m"][j]], reg(0))
                  for j in dr])
    P["Pooled law (frozen)"] = np.median(E, 0)
    env = {"pooled law, 90% coefficient interval": tuple(np.quantile(E, [0.05, 0.95], axis=0))}
    q4 = np.array([np.quantile([law(np.r_[pf["a_r"][j], pf["b_r"][j], pf["p"][j], pf["kappa"][j], pf["c_m"][j]], reg(r))
                                for j in dr4], [0.05, 0.95], axis=0) for r in range(4)])
    env["four-regime law, 90% coefficient interval over regimes"] = (q4[:, 0].min(0), q4[:, 1].max(0))
    R0 = np.array([law(psi0, reg(r)) for r in range(4)])
    env["four-regime law, posterior means, range over regimes"] = (R0.min(0), R0.max(0))
    S = np.array([law(psi, reg(r)) for psi in PSI.values() for r in range(4)])
    env["sampled identified-set envelope"] = (S.min(0), S.max(0))
    d = {"T": TaK, "e": esat(H["Td"].values)}
    Ne = lcc + ppm["c_m"] * (N - lcc)
    Np = np.clip(Ne, 1e-6, 1) ** ppm["p"]
    for k, (fn, c0) in FORMS.items():
        clr = fn(c0, d)
        P[f"{k} + CD"] = allsky(clr, N)
        P[f"{k} + PV-calibrated cloud term"] = clr * (1 - Np) + Np * (1 + ppm["kappa"] * D["dTinv"])
        c = REFIT[k]
        P[f"{k}, reference-trained"] = allsky(fn(c[:-1], d), N, c[-1])
    if "ceres" in H:
        P["CERES SYN1deg (direct)"] = H["ceres"].values / (SIGMA * TaK ** 4)
    if "era5_lw" in H and H["era5_lw"].notna().any():
        P["ERA5 (direct)"] = H["era5_lw"].values / (SIGMA * TaK ** 4)
    return P, env


GROUPS = {"published + CD": " + CD", "reference-trained": ", reference-trained", "PV-calibrated cloud term": " + PV-calibrated cloud term"}


def metrics(H, P, idx):
    L4 = SIGMA * (H["Ta"].values[idx] + 273.15) ** 4
    o = H["eps_obs"].values[idx]
    pobs = np.mean(L4 * (1 - o))
    out = {}
    for k, v in P.items():
        v = v[idx]
        m = np.isfinite(v)
        if m.sum() < 10:
            continue
        de = v[m] - o[m]
        out[k] = {"n": int(m.sum()), "RMSE_W": float(np.sqrt(np.mean((de * L4[m]) ** 2))), "MBE_W": float(np.mean(de * L4[m])),
                  "RMSE_eps": float(np.sqrt(np.mean(de ** 2))), "MBE_eps": float(np.mean(de)),
                  "r": float(np.corrcoef(v[m], o[m])[0, 1]),
                  "area_error": float(np.mean(L4[m] * (1 - o[m])) / np.mean(L4[m] * (1 - v[m])) - 1) if m.all() else np.nan,
                  "Prc_obs": float(pobs)}
    return out


def build(shift=0, dTa=0.0, with_ceres=True):
    rows = []
    for code, s in STN.items():
        h = hourly(MIN[code], shift)
        e = ERA[code]
        h = h.join(e, how="inner")
        if with_ceres:
            h["ceres"] = CER[code].reindex(h.index)
            h["era5_lw"] = ELW[code].reindex(h.index) if len(ELW[code]) else np.nan
        sp = pvlib.solarposition.get_solarposition(h.index, s["lat"], s["lon"], altitude=s["elev"])
        rain = (h["precipitation"].fillna(0) > 0.1).astype(int).rolling(3, min_periods=1).max().astype(bool)
        h = h[(sp["zenith"].values > 100) & ~rain.values & h["LWD"].notna().values].copy()
        h["site"] = code
        h["Ta_src"] = np.where(h["T2"].notna(), "station", "ERA5")
        h["Ta"] = h["T2"].where(h["T2"].notna(), h["temperature_2m"]) + dTa
        td = 243.04 * (np.log(h["RH"] / 100) + 17.625 * h["T2"] / (243.04 + h["T2"])) / (
            17.625 - np.log(h["RH"] / 100) - 17.625 * h["T2"] / (243.04 + h["T2"]))
        h["Td"] = np.where(h["T2"].notna() & h["RH"].notna(), np.minimum(td, h["T2"]), h["dew_point_2m"]) + dTa
        h = h.dropna(subset=["Ta", "Td", "cloud_cover", "cloud_cover_low", "total_column_integrated_water_vapour"])
        n0 = len(h)
        L4 = SIGMA * (h["Ta"] + 273.15) ** 4
        h = h[(h["LWD"] > 0.4 * L4) & (h["LWD"] < L4 + 25)]                    # Long and Shi comparison limits
        h.attrs["n_comparison_removed"] = n0 - len(h)
        h["n_comparison_removed"] = n0 - len(h)
        rows.append(h)
    H = pd.concat(rows)
    H["eps_obs"] = H["LWD"].values / (SIGMA * (H["Ta"].values + 273.15) ** 4)
    H["sky"] = np.where(H["cloud_cover"] < 30, "clear", np.where(H["cloud_cover"] > 70, "overcast", "partly cloudy"))
    H["night"] = (H.index - pd.Timedelta(hours=12)).normalize()
    return H


def best_of(M, group):
    c = {k: v for k, v in M.items() if k.endswith(GROUPS[group])}
    k = min(c, key=lambda k: c[k]["RMSE_W"])
    return k, c[k]


# ---------------------------------------------------------------- data
MIN, ERA, CER, ELW, grid, GRID_LW = {}, {}, {}, {}, {}, {}
for code, s in STN.items():
    m = pd.concat([x for x in (read_tab(f, code) for f in s["files"]) if x is not None]).sort_index()
    MIN[code] = m[~m.index.duplicated()]
    yrs = sorted(set(MIN[code].index.year))
    ERA[code] = era5(code, s, yrs)
    grid[code] = ERA[code].attrs["grid"]
    CER[code] = ceres(code, s, yrs)
    ELW[code] = era5_lw(code)
    print(code, "minutes", len(MIN[code]), "ERA5 grid", grid[code], flush=True)
H = build()
P, ENV = predict(H)
SITES = list(STN)

# ---------------------------------------------------------------- metrics by station and sky, and on hours with CERES
mrows = []
for code in SITES + ["all"]:
    for sky in ["all", "clear", "partly cloudy", "overcast"]:
        for subset in ("all hours", "hours with CERES"):
            idx = ((H["site"] == code) if code != "all" else pd.Series(True, index=H.index)).values
            if sky != "all":
                idx &= (H["sky"] == sky).values
            if subset == "hours with CERES":
                idx &= H["ceres"].notna().values
            if idx.sum() < 10:
                continue
            M = metrics(H, {k: v for k, v in P.items() if subset == "hours with CERES" or not k.startswith("CERES")}, idx)
            for k, v in M.items():
                mrows.append({"site": code, "sky": sky, "subset": subset, "estimate": k, **v,
                              "n_nights": int(H.loc[idx, "night"].nunique())})
MT = pd.DataFrame(mrows)
MT.to_csv(os.path.join(WORK, "bsrn_metrics.csv"), index=False)

crows = []
for code in SITES + ["all"]:
    for sky in ["all", "clear", "partly cloudy", "overcast"]:
        idx = ((H["site"] == code) if code != "all" else pd.Series(True, index=H.index)).values
        if sky != "all":
            idx &= (H["sky"] == sky).values
        o = H["eps_obs"].values[idx]
        for lev, (a, b) in ENV.items():
            crows.append({"site": code, "sky": sky, "level": lev, "n": int(idx.sum()),
                          "coverage": float(np.mean((o >= a[idx]) & (o <= b[idx]))), "median_width": float(np.median(b[idx] - a[idx]))})
CV = pd.DataFrame(crows)
CV.to_csv(os.path.join(WORK, "bsrn_coverage.csv"), index=False)

# ---------------------------------------------------------------- night-block bootstrap within stations, station-balanced means
CMP = ["Pooled law (frozen)", "published + CD", "reference-trained", "PV-calibrated cloud term"]
best = {code: {g: best_of(metrics(H, P, (H["site"] == code).values), g)[0] for g in GROUPS} for code in SITES}
B = 1000
brng = np.random.default_rng(391)
nights = {c: H.loc[H["site"] == c, "night"] for c in SITES}
groups = {}
for c in SITES:                                                          # row numbers of H, grouped by night
    rows_c = np.flatnonzero((H["site"] == c).values)
    groups[c] = {k: rows_c[v] for k, v in pd.Series(rows_c, index=nights[c].values).groupby(level=0).indices.items()}
TaK = H["Ta"].values + 273.15
L4all = SIGMA * TaK ** 4
o_all = H["eps_obs"].values


def rmse_w(est, ix):
    return float(np.sqrt(np.mean(((est[ix] - o_all[ix]) * L4all[ix]) ** 2)))


def area_err(est, ix):
    return float(np.mean(L4all[ix] * (1 - o_all[ix])) / np.mean(L4all[ix] * (1 - est[ix])) - 1)


DIRECT = {"CERES direct": ("CERES SYN1deg (direct)", "ceres"), "ERA5 direct": ("ERA5 (direct)", "era5_lw")}
DIRECT = {k: v for k, v in DIRECT.items() if v[0] in P}
HAS = {k: H[col].notna().values for k, (_, col) in DIRECT.items()}


def one(c, ix):
    """Law, best of each benchmark group and the direct products (each with the law on the same hours) on rows ix of station c."""
    r = {"law": rmse_w(P["Pooled law (frozen)"], ix), "law_area": area_err(P["Pooled law (frozen)"], ix)}
    for g in GROUPS:
        r[g], r[g + "_area"] = rmse_w(P[best[c][g]], ix), area_err(P[best[c][g]], ix)
    for k, (est, _) in DIRECT.items():
        jx = ix[HAS[k][ix]]
        r[k], r[k + "_area"] = rmse_w(P[est], jx), area_err(P[est], jx)
        r[f"law ({k} hours)"], r[f"law ({k} hours)_area"] = rmse_w(P["Pooled law (frozen)"], jx), area_err(P["Pooled law (frozen)"], jx)
    for k in list(r):
        if k.endswith("_area"):
            r[k[:-5] + "_absarea"] = abs(r[k])
    return r


bt = {c: [] for c in SITES}
for b in range(B):
    for c in SITES:
        ks = list(groups[c])
        pick = brng.integers(0, len(ks), len(ks))
        bt[c].append(one(c, np.concatenate([groups[c][ks[i]] for i in pick])))
FULL = {c: one(c, np.flatnonzero((H["site"] == c).values)) for c in SITES}
FULL["station-balanced"] = {k: float(np.mean([FULL[s][k] for s in SITES])) for k in FULL[SITES[0]]}
BTD = {c: pd.DataFrame(bt[c]) for c in SITES}
BTD["station-balanced"] = sum(BTD[s] for s in SITES) / len(SITES)
QK = ["law"] + list(GROUPS) + [x for k in DIRECT for x in (k, f"law ({k} hours)")]
brows = []
for c in SITES + ["station-balanced"]:
    df, full = BTD[c], FULL[c]
    for k in QK:
        q5, q95 = np.quantile(df[k], [0.05, 0.95])
        brows.append({"site": c, "quantity": f"RMSE_W, {k}", "estimate": full[k], "q05": q5, "q95": q95})
        a5, a95 = np.quantile(df[k + "_area"], [0.05, 0.95])
        brows.append({"site": c, "quantity": f"area_error, {k}", "estimate": full[k + "_area"], "q05": a5, "q95": a95})
        if c == "station-balanced":
            a5, a95 = np.quantile(df[k + "_absarea"], [0.05, 0.95])
            brows.append({"site": c, "quantity": f"abs_area_error, {k}", "estimate": full[k + "_absarea"], "q05": a5, "q95": a95})
        if k not in ["law"] + list(GROUPS):
            if not k.startswith("law ("):
                dd = df[f"law ({k} hours)"] - df[k]
                brows.append({"site": c, "quantity": f"RMSE_W, law minus {k}", "estimate": full[f"law ({k} hours)"] - full[k],
                              "q05": float(np.quantile(dd, 0.05)), "q95": float(np.quantile(dd, 0.95))})
            continue
        if k != "law":
            dd = df["law"] - df[k]
            brows.append({"site": c, "quantity": f"RMSE_W, law minus {k}", "estimate": full["law"] - full[k],
                          "q05": float(np.quantile(dd, 0.05)), "q95": float(np.quantile(dd, 0.95))})
BT = pd.DataFrame(brows)
BT.to_csv(os.path.join(WORK, "bsrn_bootstrap.csv"), index=False)

# ---------------------------------------------------------------- sensitivity: air temperature and averaging window
srows = []
for lab, kw in [("main", {})] + [(f"Ta {d:+g} K", {"dTa": d}) for d in (-2.0, -1.0, -0.5, -0.2, 0.2, 0.5, 1.0, 2.0)] + \
                [("window -30 min", {"shift": -30}), ("window +30 min", {"shift": 30})]:
    Hs = build(with_ceres=False, **kw) if lab != "main" else H
    Ps, _ = predict(Hs.drop(columns=["ceres"], errors="ignore"))
    for code in SITES:
        Ms = metrics(Hs, Ps, (Hs["site"] == code).values)
        r = {"case": lab, "site": code, "n": Ms["Pooled law (frozen)"]["n"], "law RMSE_W": Ms["Pooled law (frozen)"]["RMSE_W"],
             "law RMSE_eps": Ms["Pooled law (frozen)"]["RMSE_eps"], "law area_error": Ms["Pooled law (frozen)"]["area_error"]}
        for g in GROUPS:
            k, v = best_of(Ms, g)
            r[f"best {g} RMSE_W"], r[f"best {g}"] = v["RMSE_W"], k
        r["law best"] = r["law RMSE_W"] < min(r[f"best {g} RMSE_W"] for g in GROUPS)
        srows.append(r)
SE = pd.DataFrame(srows)
SE.to_csv(os.path.join(WORK, "bsrn_sensitivity.csv"), index=False)

PV = pd.DataFrame(prov)
PV.to_csv(os.path.join(WORK, "bsrn_files.csv"), index=False)
H.drop(columns=["night"]).to_csv(os.path.join(WORK, "bsrn_hourly.csv"))
summ = {"grid": grid, "n_hours": int(len(H)), "n_hours_site": H["site"].value_counts().to_dict(),
        "n_nights_site": H.groupby("site")["night"].nunique().to_dict(),
        "share_site": (H["site"].value_counts(normalize=True)).to_dict(),
        "Ta_from_station_share": float((H["Ta_src"] == "station").mean()), "rain_screen_mm_h": 0.1, "ndraw": int(len(dr)),
        "n_identified_set_coefficient_sets": len(PSI), "n_sampled_members": int(len(mem)),
        "comparison_test_removed": H.groupby("site")["n_comparison_removed"].first().to_dict(),
        "minutes_qc": PV.groupby("site")[["minutes", "lwd_valid", "after_physically_possible", "after_extremely_rare"]].sum().to_dict(),
        "months": {c: sorted(set(H.loc[H["site"] == c].index.strftime("%Y-%m"))) for c in STN},
        "best": best, "bootstrap_B": B, "ceres_hours": int(H["ceres"].notna().sum()),
        "ceres_hours_site": H[H["ceres"].notna()]["site"].value_counts().to_dict(),
        "era5_lw_grid": GRID_LW, "era5_lw_hours_site": H[H["era5_lw"].notna()]["site"].value_counts().to_dict(),
        "law_beats_published_CD_Ta_up_to_1K": bool((SE[~SE["case"].isin(["Ta -2 K", "Ta +2 K"])]["law RMSE_W"]
                                                    < SE[~SE["case"].isin(["Ta -2 K", "Ta +2 K"])]["best published + CD RMSE_W"]).all()),
        "law_best_in_all_sensitivity_cases": bool(SE["law best"].all()),
        "law_beats_published_CD_in_all_sensitivity_cases": bool((SE["law RMSE_W"] < SE["best published + CD RMSE_W"]).all())}
json.dump(summ, open(os.path.join(WORK, "bsrn_validation.json"), "w"), indent=1, default=str)
pd.set_option("display.width", 250)
show = MT[(MT["sky"] == "all") & (MT["subset"] == "all hours")]
print(show.pivot(index="estimate", columns="site", values="RMSE_W").round(1).sort_values("all").to_string())
print(MT[(MT["subset"] == "hours with CERES") & (MT["sky"] == "all")].pivot(index="estimate", columns="site", values="RMSE_W")
      .round(1).sort_values("all").head(8).to_string())
print(CV[CV["sky"] == "all"].pivot(index="level", columns="site", values="coverage").round(3).to_string())
print(BT.round(3).to_string())
print(SE.round(3).to_string())
print(json.dumps({k: v for k, v in summ.items() if k not in ("months",)}, indent=1, default=str))
