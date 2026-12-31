"""MERRA-2 hourly surface longwave (M2T1NXRAD v5.12.4: LWGAB, LWGABCLR, EMIS) over Thailand, subset through
Earthdata Cloud OPeNDAP (DAP4), one small file per day. Granule names come from CMR, so reprocessed streams
(400/401) are handled. Needs an Earthdata bearer token in the file named by EARTHDATA_TOKEN_FILE (default: earthdata_token.txt next to the package folder; never include it in the package). Resumable.

usage: py 23_merra2_download.py [YYYY-MM-DD YYYY-MM-DD]"""
from common import ROOT  # noqa: E402  package-relative paths
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from urllib.parse import quote

import pandas as pd
import requests

from common import WORK

OUT = os.path.join(WORK, "merra2")
os.makedirs(OUT, exist_ok=True)
TOKEN = open(os.environ.get("EARTHDATA_TOKEN_FILE", os.path.join(os.path.dirname(ROOT), "earthdata_token.txt"))).read().strip()
HDR = {"Authorization": f"Bearer {TOKEN}"}
COLL = "C1276812851-GES_DISC"
SUB = "[0:1:23][190:1:222][442:1:459]"     # 5-21 N (0.5 deg), 96.25-106.875 E (0.625 deg)
CE = ";".join([f"/{v}{SUB}" for v in ("LWGAB", "LWGABCLR", "EMIS")] + ["/time", "/lat[190:1:222]", "/lon[442:1:459]"])
d0, d1 = (sys.argv[1], sys.argv[2]) if len(sys.argv) > 2 else ("2023-01-01", "2026-10-20")


def granules(t0, t1):
    out, after = [], None
    while True:
        h = {"CMR-Search-After": after} if after else {}
        r = requests.get("https://cmr.earthdata.nasa.gov/search/granules.umm_json", headers=h, timeout=60,
                         params={"short_name": "M2T1NXRAD", "version": "5.12.4", "page_size": 2000,
                                 "temporal": f"{t0}T00:00:00Z,{t1}T23:59:59Z"})
        r.raise_for_status()
        out += [it["umm"]["GranuleUR"] for it in r.json()["items"]]
        after = r.headers.get("CMR-Search-After")
        if not after:
            return out


def get(ur):
    day = ur.split(".")[-2]
    fn = os.path.join(OUT, f"m2rad_{day}.nc4")
    if os.path.exists(fn) and os.path.getsize(fn) > 1000:
        return "skip"
    url = f"https://opendap.earthdata.nasa.gov/collections/{COLL}/granules/{quote(ur)}.dap.nc4"
    for attempt in range(5):
        try:
            r = requests.get(url, params={"dap4.ce": CE}, headers=HDR, timeout=180)
        except requests.RequestException:
            time.sleep(10 * (attempt + 1))
            continue
        if r.status_code == 200 and r.content[:4] == b"\x89HDF":
            open(fn + ".part", "wb").write(r.content)
            os.replace(fn + ".part", fn)
            return "ok"
        if r.status_code in (401, 403):
            return f"auth {r.status_code}"
        time.sleep(10 * (attempt + 1))
    return "failed"


if __name__ == "__main__":
    urs = granules(d0, d1)
    print("granules:", len(urs), flush=True)
    with ThreadPoolExecutor(4) as ex:
        res = list(ex.map(get, urs))
    s = pd.Series(res, index=urs)
    print(s.value_counts().to_string())
    print("not downloaded:", list(s.index[~s.isin(["ok", "skip"])])[:20])
