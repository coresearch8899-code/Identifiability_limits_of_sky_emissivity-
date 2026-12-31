"""Irradiance channel check (sixth revision). The station export names the two pyranometer channels the wrong way round:
the column read as global horizontal (G_ghi) behaves as a tilted sensor and the column read as plane of array (G_poa) as a
horizontal one (clear-sky ratio to ERA5 GHI). Night-time analyses do not use irradiance; the two daytime checks that do are
repeated here with the channels exchanged: (1) the clock lag against Ineichen clear-sky GHI and the half-energy offset of
script 03a, (2) the transposition fit of script 03 (same clear-sky screen, grid extended to 30 deg tilt).
Output: work/stats_channel_check.json (the adopted values of scripts 03 and 03a are not changed)."""
import json
import os

import numpy as np
import pandas as pd
import pvlib

from common import CLOCK_CORR_MIN, SITE_ALT, SITE_LAT, SITE_LON, TZ_OFFSET_H, WORK

st = pd.read_pickle(os.path.join(WORK, "station_5min.pkl"))
era = pd.read_pickle(os.path.join(WORK, "era5_site_hourly.pkl"))
st.index = st.index - pd.Timedelta(hours=TZ_OFFSET_H)                    # logger time -> UTC, clock not yet corrected
st = st[~st.index.duplicated()]
GH, GT = st["G_poa"], st["G_ghi"]                                         # true horizontal, true tilted
loc = pvlib.location.Location(SITE_LAT, SITE_LON, altitude=SITE_ALT)
out = {"adopted_clock_corr_min": CLOCK_CORR_MIN}

# ---- (1) clock lag, as script 03a, on the horizontal channel
cs0 = pd.Series(loc.get_clearsky(st.index, model="ineichen")["ghi"].values, st.index)
day = (GH.index + pd.Timedelta(hours=TZ_OFFSET_H)).normalize()
kd = GH.groupby(day).sum() / cs0.groupby(day).sum()
var = (GH - cs0).abs().groupby(day).mean() / cs0.groupby(day).mean()
clear_days = kd[(kd > 0.75) & (var < 0.20)].index
m = day.isin(clear_days) & GH.notna()
res = []
for shift in range(-60, 61, 2):
    cs = pd.Series(loc.get_clearsky(st.index[m] + pd.Timedelta(minutes=shift), model="ineichen")["ghi"].values, st.index[m])
    d = GH[m] - cs * (GH[m].sum() / cs.sum())
    res.append((shift, float(np.sqrt((d ** 2).mean()))))
best = min(res, key=lambda r: r[1])
half = []
for dd in clear_days:
    gd = GH[day == dd].dropna()
    c = gd.cumsum() / gd.sum()
    t_half = c.index[np.searchsorted(c.values, 0.5)]
    z = loc.get_solarposition(pd.date_range(dd - pd.Timedelta(hours=TZ_OFFSET_H), periods=288, freq="5min"), method="nrel_numpy")["zenith"]
    half.append((t_half - z.idxmin()).total_seconds() / 60)
out.update(clock_clear_days=int(len(clear_days)), clock_best_shift_min=int(best[0]),
           clock_half_energy_offset_min_q25_q50_q75=[float(x) for x in np.percentile(half, [25, 50, 75])])
print("clock:", out)

# ---- (2) transposition fit with the exchanged channels (clock corrected as adopted)
s2 = st.copy()
s2.index = s2.index + pd.Timedelta(minutes=CLOCK_CORR_MIN)
s2 = s2.reindex(pd.date_range(s2.index[0].ceil("1h"), s2.index[-1], freq="5min"))
H, T = s2["G_poa"], s2["G_ghi"]
sp = loc.get_solarposition(s2.index, method="nrel_numpy")
cs = loc.get_clearsky(s2.index, model="ineichen")
tcc5 = era["tcc"].reindex(s2.index, method="nearest", tolerance=pd.Timedelta("31min"))
clear = (sp["zenith"].values < 70) & H.notna() & T.notna() & (H / cs["ghi"]).between(0.85, 1.10) & (tcc5 < 0.1)
sub = s2.loc[clear]
zen, azs = pd.Series(sp.loc[clear, "zenith"].values, sub.index), pd.Series(sp.loc[clear, "azimuth"].values, sub.index)
er = pvlib.irradiance.erbs(sub["G_poa"], zen, sub.index)
dni_extra = pvlib.irradiance.get_extra_radiation(sub.index)
obs = sub["G_ghi"].values
fit = (np.inf,)
for tilt in np.arange(0, 30.5, 0.5):
    for azi in np.arange(0, 360, 5):
        poa = pvlib.irradiance.get_total_irradiance(tilt, azi, zen, azs, er["dni"], sub["G_poa"], er["dhi"], dni_extra=dni_extra,
                                                    model="perez", albedo=0.2)["poa_global"].values
        k = np.isfinite(poa)
        gain = float(np.sum(poa[k] * obs[k]) / np.sum(poa[k] ** 2))
        rmse = float(np.sqrt(np.mean((gain * poa[k] - obs[k]) ** 2)))
        if rmse < fit[0]:
            fit = (rmse, float(tilt), float(azi), gain)
rat = (sub["G_ghi"] / sub["G_poa"]).groupby(sub.index.month).median()
out.update(n_clear_tilt=int(clear.sum()), tilt_fit=fit[1], azimuth_fit=fit[2], tilt_gain=round(fit[3], 3), tilt_rmse=round(fit[0], 1),
           Fs=float((1 + np.cos(np.radians(fit[1]))) / 2), ratio_by_month={int(k): round(float(v), 3) for k, v in rat.items()})
json.dump(out, open(os.path.join(WORK, "stats_channel_check.json"), "w"), indent=1)
print(json.dumps(out, indent=1))
