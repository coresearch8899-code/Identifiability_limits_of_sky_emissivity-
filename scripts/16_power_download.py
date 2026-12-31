"""Download hourly CERES SYN1deg surface longwave (via NASA POWER) as a second, independent
reference: at the site (Sep 2024 - Oct 2026) and at eight sites across Thailand (2023-2025)."""
import json
import os
import time
import urllib.request

from common import SITE_LAT, SITE_LON, WORK

OUT = os.path.join(WORK, "power")
os.makedirs(OUT, exist_ok=True)
SITES = {"site": (SITE_LAT, SITE_LON),
         "MaeHongSon": (19.30, 97.97), "Phitsanulok": (16.82, 100.26), "KhonKaen": (16.43, 102.83),
         "Ubon": (15.25, 104.85), "Bangkok": (13.75, 100.50), "Chumphon": (10.50, 99.18),
         "Phuket": (7.88, 98.39), "HatYai": (7.00, 100.47)}
PARAMS = "ALLSKY_SFC_LW_DWN,CLRSKY_SFC_LW_DWN,T2M"


def get(lat, lon, start, end):
    url = (f"https://power.larc.nasa.gov/api/temporal/hourly/point?parameters={PARAMS}&community=RE"
           f"&longitude={lon}&latitude={lat}&start={start}&end={end}&format=JSON&time-standard=UTC")
    for attempt in range(4):
        try:
            with urllib.request.urlopen(url, timeout=300) as r:
                return json.loads(r.read())
        except Exception as e:
            print("retry", attempt, e)
            time.sleep(10)
    raise RuntimeError(url)


jobs = [("site", s, e) for s, e in [("20240901", "20250831"), ("20250901", "20261020")]]
jobs += [(k, f"{y}0101", f"{y}1231") for k in SITES if k != "site" for y in (2023, 2024, 2025)]
for name, s, e in jobs:
    fn = os.path.join(OUT, f"{name}_{s}_{e}.json")
    if os.path.exists(fn):
        continue
    lat, lon = SITES[name]
    d = get(lat, lon, s, e)
    json.dump(d, open(fn, "w"))
    last = max(k for k, v in d["properties"]["parameter"]["ALLSKY_SFC_LW_DWN"].items() if v > -900)
    print(name, s, e, "last valid hour:", last, flush=True)
