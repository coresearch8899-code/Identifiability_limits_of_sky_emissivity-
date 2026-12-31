"""Timing check of the POWER hourly series against ERA5 at the site: correlation by lag for
LW (CERES SYN1deg) and T2M (MERRA-2), over all hours and over night hours only."""
import json
import os

import numpy as np
import pandas as pd

from ceres import load
from common import WORK

era = pd.read_pickle(os.path.join(WORK, "era5_site_hourly.pkl"))
p = load("site")
res = {}
for var, ref in [("lw", era["strd"]), ("t2m", era["t2m"] - 273.15)]:
    r_all, r_night = {}, {}
    for lag in range(-4, 6):
        x = p[var].copy()
        x.index = x.index + pd.Timedelta(hours=lag)
        j = pd.concat([x, ref], axis=1, join="inner").dropna()
        r_all[lag] = round(float(np.corrcoef(j.iloc[:, 0], j.iloc[:, 1])[0, 1]), 4)
        hl = (j.index.hour + 7) % 24
        jn = j[(hl >= 21) | (hl <= 4)]
        # night-time anomalies from the nightly mean remove the shared diurnal/seasonal signal
        key = (jn.index + pd.Timedelta(hours=7) - pd.Timedelta(hours=12)).normalize()
        an = jn - jn.groupby(key).transform("mean")
        r_night[lag] = round(float(np.corrcoef(an.iloc[:, 0], an.iloc[:, 1])[0, 1]), 4)
    res[var] = {"all_hours": r_all, "night_anomalies": r_night}
    print(var, "all:", r_all)
    print(var, "night anomalies:", r_night)
# diurnal phase: hour (UTC) of the mean-cycle maximum
for var, ref in [("lw", era["strd"])]:
    print("POWER LW mean-cycle peak UTC hour:", int(p[var].groupby(p.index.hour).mean().idxmax()),
          "| ERA5 strd (hour-ending) peak:", int(ref.groupby(ref.index.hour).mean().idxmax()))
json.dump(res, open(os.path.join(WORK, "stats_ceres_timing.json"), "w"), indent=1)
