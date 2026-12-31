"""Clock-correction sensitivity (sixth revision).

The adopted clock correction (-20 min, script 03a) was derived from the channel labelled global horizontal, which is the
tilted pyranometer (script 03b). On the horizontal channel the same clear-day fit gives a lag of about 6 min. This script
rebuilds the hourly series with the alternative correction in a separate folder (M1_ROOT=work_clock<N>/..., the adopted
files are not touched), refits Year 1 (script 05) and compares on the adopted hold-out hours: posterior means, the law against
ERA5, CERES and MERRA-2, the hold-out mean law emissivity and the mean cooling potential of Eq. (13). The law uses ERA5
inputs only, so differences come from the calibration (station series shifted by the clock).
usage: py 42_clock_sensitivity.py [minutes]   (default -5; a multiple of the 5-min sampling, nearest to the 6-min fit)
Output: work/clock_sensitivity.csv."""
import json
import os
import shutil
import subprocess
import sys

import jax.numpy as jnp
import numpy as np
import pandas as pd

import model as M
from common import DATA, ROOT, STATION, WORK
from idset_core import holdout

MIN = int(sys.argv[1]) if len(sys.argv) > 1 else -5
SB = os.path.join(ROOT, f"sandbox_clock{MIN:+d}")
os.makedirs(os.path.join(SB, "work"), exist_ok=True)
for f in ("station_5min.pkl", "era5_site_hourly.pkl"):
    if not os.path.exists(os.path.join(SB, "work", f)):
        shutil.copy2(os.path.join(WORK, f), os.path.join(SB, "work", f))
env = {**os.environ, "M1_ROOT": SB, "M1_DATA": DATA, "M1_STATION": STATION, "M1_CLOCK_MIN": str(MIN)}
here = os.path.dirname(os.path.abspath(__file__))
if not os.path.exists(os.path.join(SB, "work", "posterior_fwd.npz")):
    for cmd in (["03_preprocess.py"], ["04_regimes.py"], ["05_fit_bayes.py", "fwd"]):
        print("running", *cmd, flush=True)
        subprocess.run([sys.executable, os.path.join(here, cmd[0]), *cmd[1:]], env=env, cwd=here, check=True,
                       stdout=subprocess.DEVNULL)

ev, He, D2, Le, REF = holdout()                       # adopted hold-out hours and references
r = He["regime"].values.astype(int)
hs = pd.read_pickle(os.path.join(SB, "work", "hourly.pkl"))
rows = []
for tag, wdir in [(f"adopted ({-20:+d} min)", WORK), (f"alternative ({MIN:+d} min)", os.path.join(SB, "work"))]:
    p = dict(np.load(os.path.join(wdir, "posterior_fwd.npz")))
    st = json.load(open(os.path.join(wdir, "stats_fit_fwd.json")))
    law = np.array([np.asarray(M.eps_allsky(jnp.asarray(He["tcwv"].values),
                                            M.n_eff(jnp.asarray(He["tcc"].values), jnp.asarray(He["lcc"].values), p["c_m"][i]),
                                            jnp.asarray(He["dTinv"].values), p["a_r"][i][r], p["b_r"][i][r], p["p"][i], p["kappa"][i]))
                    for i in range(0, len(p["p"]), 40)])
    lm = law.mean(0)
    qd = np.array([np.nanmean(Le * (1 - e)) for e in law])
    row = {"clock": tag, "n_train": st["n_train"], "divergences": st["divergences"], "max_rhat": st["max_rhat"],
           **{k: float(np.mean(p[k])) for k in ("eps_m", "a_h", "b_h", "n_h", "delta_s", "f_dew", "C", "sigma_y")},
           "law_mean_holdout": float(lm.mean()), "q_cool_P50": float(np.median(qd))}
    for nm, ref in REF.items():
        ok = np.isfinite(ref)
        d = lm[ok] - ref[ok]
        row[f"MBE_{nm}"], row[f"RMSE_{nm}"] = float(d.mean()), float(np.sqrt(np.mean(d ** 2)))
    rows.append(row)
out = pd.DataFrame(rows)
out.loc[len(out)] = {"clock": "difference", **{c: out[c].iloc[1] - out[c].iloc[0] for c in out.columns
                                               if c != "clock" and np.issubdtype(out[c].dtype, np.number)}}
# station series: how far the shifted hourly module and air temperatures move on the common nocturnal hours
h0 = pd.read_pickle(os.path.join(WORK, "hourly.pkl"))
com = h0.index.intersection(hs.index)
u = h0.loc[com, "use"].astype(bool) & hs.loc[com, "use"].astype(bool)
dd = {f"d_{c}_rms": float(np.sqrt(np.nanmean((hs.loc[com[u], c] - h0.loc[com[u], c]) ** 2))) for c in ("Tm", "Ta", "dTdt") if c in h0}
out["note"] = json.dumps({"hours_use_adopted": int(h0["use"].sum()), "hours_use_alt": int(hs["use"].sum()), **dd})
out.to_csv(os.path.join(WORK, f"clock_sensitivity.csv"), index=False)
print(out.drop(columns="note").round(4).T.to_string())
print(out["note"].iloc[0])
