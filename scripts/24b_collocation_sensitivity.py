"""Sensitivity of the extended collocation to an assumed CERES-MERRA-2 error correlation (CERES SYN1deg uses GMAO
atmospheric profiles, so the two products may share errors), in emissivity and in W m-2.

With an assumed error covariance c = rho * s_C * s_M between CERES (C) and MERRA-2 (M), Q_CM is replaced by Q_CM - c in
every estimator, and c is found by fixed-point iteration. Output: work/collocation_sensitivity.csv."""
import glob
import os

import numpy as np
import pandas as pd
import xarray as xr

from ceres import aligned
from common import SIGMA, WORK

ev = pd.read_pickle(os.path.join(WORK, "hourly_eval_fwd.pkl"))
ev = ev[ev["sel"]].copy()
hr = pd.read_pickle(os.path.join(WORK, "hourly.pkl"))
L = SIGMA * (hr.loc[ev.index, "Ta"].values + 273.15) ** 4
m2f = sorted(glob.glob(os.path.join(WORK, "merra2", "m2rad_*.nc4")))
lw = xr.concat([xr.open_dataset(f)[["LWGAB", "EMIS"]].sel(lat=20.0, lon=100.0, method="nearest").load() for f in m2f], "time")
m2 = (lw["LWGAB"] / lw["EMIS"]).to_series()
m2.index = m2.index + pd.Timedelta(minutes=30)
ev["cer"] = aligned("site")["lw"].reindex(ev.index).values / L
ev["m2"] = m2.reindex(ev.index).values / L
ev["L"] = L


def ec(X, rho):
    Q = np.cov(X.T)
    E, C, Mm, Z = 0, 1, 2, 3
    c = 0.0
    for _ in range(50):
        qcm = Q[C, Mm] - c
        sC = np.sqrt(max(Q[C, C] - Q[C, E] * qcm / Q[E, Mm], 0))
        sM = np.sqrt(max(Q[Mm, Mm] - Q[Mm, E] * qcm / Q[E, C], 0))
        c_new = rho * sC * sM
        if abs(c_new - c) < 1e-12:
            break
        c = c_new
    qcm = Q[C, Mm] - c
    sE = np.sqrt(max(Q[E, E] - Q[E, C] * Q[E, Mm] / qcm, 0))
    sZ = np.sqrt(max(Q[Z, Z] - Q[Z, C] * Q[Z, Mm] / qcm, 0))
    sEZ = Q[E, Z] - 0.5 * (Q[E, C] * Q[Z, Mm] + Q[E, Mm] * Q[Z, C]) / qcm
    return {"sd_ERA5": sE, "sd_CERES": sC, "sd_MERRA2": sM, "sd_Z": sZ, "rho_ERA5_Z": sEZ / (sE * sZ) if sE * sZ > 0 else np.nan}


rows = []
for z, lab in [("law", "Proposed law"), ("ret", "Retrieval")]:
    X = ev[["ref", "cer", "m2", z, "L"]].dropna()
    for unit in ("emissivity", "W m-2"):
        A = X[["ref", "cer", "m2", z]].values * (X[["L"]].values if unit == "W m-2" else 1.0)
        for rho in (0.0, 0.2, 0.4):
            rows.append({"fourth": lab, "unit": unit, "assumed_rho_CERES_MERRA2": rho} | ec(A, rho))
out = pd.DataFrame(rows)
out.to_csv(os.path.join(WORK, "collocation_sensitivity.csv"), index=False)
print(out.round(4).to_string())
