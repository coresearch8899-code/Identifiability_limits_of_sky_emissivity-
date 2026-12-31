"""Sky-view-factor sensitivity (sixth revision).

The two irradiance channels of the station export carry exchanged names: the channel labelled horizontal is the tilted
pyranometer and the reverse. With the channels exchanged, the transposition fit of script 03 (same grid and clear-sky
screen, script 03 swap check) gives a sensor plane of 16.5 deg facing azimuth 210 deg, instead of 11.5 deg facing 30 deg, and
F_s = 0.979 instead of 0.990. The sensor plane is not the module plane (the modules follow roof surfaces of several,
undocumented orientations), so F_s remains an assumption. This script compares the adopted Year 1 fit (F_s from 11.5 deg)
with a refit at 16.5 deg (run first: TILT_DEG=16.5 FIT_TAG=_tilt165 py 05_fit_bayes.py fwd) on the hold-out hours:
law agreement with ERA5, CERES and MERRA-2, posterior means of the module parameters, the hold-out mean law emissivity and the
mean cooling potential of Eq. (13).
Output: work/fs_sensitivity.csv."""
import json
import os

import jax.numpy as jnp
import numpy as np
import pandas as pd

import model as M
from common import SIGMA, WORK
from idset_core import holdout

ev, He, D2, Le, REF = holdout()
r = He["regime"].values.astype(int)
rows = []
for tag, fn, tilt in [("adopted (11.5 deg, F_s 0.990)", "posterior_fwd.npz", 11.5),
                      ("sensor plane after channel exchange (16.5 deg, F_s 0.979)", "posterior_fwd_tilt165.npz", 16.5)]:
    p = dict(np.load(os.path.join(WORK, fn)))
    st = json.load(open(os.path.join(WORK, fn.replace("posterior", "stats_fit").replace(".npz", ".json"))))
    draws = range(0, len(p["p"]), 40)
    law = np.array([np.asarray(M.eps_allsky(jnp.asarray(He["tcwv"].values),
                                            M.n_eff(jnp.asarray(He["tcc"].values), jnp.asarray(He["lcc"].values), p["c_m"][i]),
                                            jnp.asarray(He["dTinv"].values), p["a_r"][i][r], p["b_r"][i][r], p["p"][i], p["kappa"][i]))
                    for i in draws])
    lm = law.mean(0)
    qd = np.array([np.nanmean(Le * (1 - e)) for e in law])
    row = {"fit": tag, "tilt_deg": tilt, "F_s": float(st["Fs"]), "divergences": st["divergences"], "max_rhat": st["max_rhat"],
           **{k: float(np.mean(p[k])) for k in ("eps_m", "a_h", "b_h", "n_h", "delta_s", "f_dew", "C")},
           "law_mean_holdout": float(lm.mean()), "q_cool_P50": float(np.median(qd)),
           "q_cool_P05": float(np.quantile(qd, 0.05)), "q_cool_P95": float(np.quantile(qd, 0.95))}
    for nm, ref in REF.items():
        ok = np.isfinite(ref)
        d = lm[ok] - ref[ok]
        row[f"MBE_{nm}"], row[f"RMSE_{nm}"] = float(d.mean()), float(np.sqrt(np.mean(d ** 2)))
    rows.append(row)
out = pd.DataFrame(rows)
out.loc[len(out)] = {"fit": "difference (refit minus adopted)", **{c: out[c].iloc[1] - out[c].iloc[0] for c in out.columns
                                                                   if c != "fit" and np.issubdtype(out[c].dtype, np.number)}}
out.to_csv(os.path.join(WORK, "fs_sensitivity.csv"), index=False)
print(out.round(4).T.to_string())
