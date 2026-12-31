"""CERES SYN1deg hourly surface longwave (via NASA POWER) as a second reference."""
import glob
import json
import os

import numpy as np
import pandas as pd

from common import WORK

PDIR = os.path.join(WORK, "power")


def load(name):
    """Hourly all-sky and clear-sky downwelling LW (W m-2) and MERRA-2 T2M, stamped as in POWER (UTC)."""
    parts = []
    for fn in sorted(glob.glob(os.path.join(PDIR, f"{name}_*.json"))):
        p = json.load(open(fn))["properties"]["parameter"]
        df = pd.DataFrame({k: pd.Series(v) for k, v in p.items()})
        df.index = pd.to_datetime(df.index, format="%Y%m%d%H")
        parts.append(df)
    df = pd.concat(parts).sort_index()
    df = df[~df.index.duplicated()].replace(-999.0, np.nan)
    return df.rename(columns={"ALLSKY_SFC_LW_DWN": "lw", "CLRSKY_SFC_LW_DWN": "lwc", "T2M": "t2m"})


LAG_H = 1   # POWER labels an hour by its start; +1 h gives the ERA5 hour-ending convention.
# Chosen from MERRA-2 T2M (best match to ERA5 t2m at +1 h) and from the 1-h offset between the
# diurnal LW maxima (16b_ceres_timing.py), not by tuning the LW series to agree with ERA5.


def aligned(name, ref=None):
    """Return the CERES series re-stamped to the end of its averaging hour (the ERA5 convention)."""
    df = load(name)
    df.index = df.index + pd.Timedelta(hours=LAG_H)
    return df
