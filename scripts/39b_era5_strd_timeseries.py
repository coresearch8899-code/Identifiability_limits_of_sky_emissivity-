"""Faster alternative to 39a: ERA5 strd at the BSRN stations from the CDS point time-series dataset
(reanalysis-era5-single-levels-timeseries), one request per station for the whole period. Needs CDSAPI_URL and CDSAPI_KEY in
the environment; no key is stored here. Output: Data/era5_strd_ts/{code}.(nc|csv|zip), read by 39_bsrn_validation.py."""
import json
import os
import sys

import cdsapi

BS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "Data")
OUT = os.path.join(BS, "era5_strd_ts")
os.makedirs(OUT, exist_ok=True)
J = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "work", "bsrn_validation.json")))
STN = {"DAR": (-12.425, 130.891), "ISH": (24.3367, 124.1644), "COC": (-12.193, 96.835)}
code = sys.argv[1]
lat, lon = STN[code]
m = J["months"][code]
start, end = f"{m[0]}-01", (__import__("pandas").Period(m[-1]) + 1).start_time.strftime("%Y-%m-%d")
f = os.path.join(OUT, f"{code}.zip")
if not os.path.exists(f):
    cdsapi.Client().retrieve("reanalysis-era5-single-levels-timeseries",
                             {"variable": ["surface_thermal_radiation_downwards"], "location": {"latitude": lat, "longitude": lon},
                              "date": [f"{start}/{end}"], "data_format": "csv"}, f)
print(code, "done", f)
