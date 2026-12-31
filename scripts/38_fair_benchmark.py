"""Reference-trained benchmarks (second revision).

The six classical clear-sky formulas of Table 2 keep their functional forms, but their coefficients are refitted by least
squares to the ERA5 emissivity of the Year 1 night-time hours used for calibration, with the Crawford-Duchon cloud correction
(variant 'CD') or with a fitted cloud exponent, eps = eps_clr (1 - N^p) + N^p (variant 'CD, p fitted'). They are evaluated on
the same screened hold-out hours as the law (Table 7) against ERA5 (not independent of the fit), CERES and MERRA-2. The
PV-calibrated law never sees a longwave reference, so this comparison asks what a reference-calibrated formula achieves where a
reference exists. Output: work/fair_benchmark.csv."""
import os

import numpy as np
import pandas as pd
from scipy.optimize import least_squares

from bench_forms import FORMS, allsky
from common import SIGMA, WORK, esat
from idset_core import Y1, holdout, hr

ev, H2, D2, L2, REF = holdout()


def inputs(H):
    T = H["Ta"].values + 273.15
    e = esat(H["Td"].values)
    return {"T": T, "e": e, "N": np.clip(H["tcc"].values, 0, 1), "ref": H["strd"].values / (SIGMA * T ** 4)}


tr = hr[Y1]
tr = tr[np.isfinite(tr["strd"].values) & np.isfinite(tr["Td"].values) & np.isfinite(tr["tcc"].values)]
d1, d2 = inputs(tr), inputs(H2)
q = lambda e: float(np.nanmean(L2 * (1 - e)))
Q50 = float(pd.read_csv(os.path.join(WORK, "cooling_design.csv")).set_index("source").loc["law, posterior P50", "q_mean"])


def score(e):
    out = {}
    for k, v in REF.items():
        m = np.isfinite(v) & np.isfinite(e)
        out[f"RMSE_{k}"] = float(np.sqrt(np.mean((e[m] - v[m]) ** 2)))
        out[f"MBE_{k}"] = float(np.mean(e[m] - v[m]))
    return out


rows = []
for name, (fn, c0) in FORMS.items():
    rows.append({"estimate": name, "variant": "published, CD", "coefficients": "; ".join(f"{x:.4g}" for x in c0),
                 **score(allsky(fn(c0, d2), d2["N"])), "q_cool": q(allsky(fn(c0, d2), d2["N"]))})
    for var in ("CD", "CD, p fitted"):
        npar = len(c0) + (var != "CD")
        f = lambda c: allsky(fn(c[:len(c0)], d1), d1["N"], c[-1] if var != "CD" else None) - d1["ref"]
        x0 = np.r_[c0, 1.0] if var != "CD" else np.array(c0, float)
        r = least_squares(f, x0, x_scale="jac", max_nfev=2000)
        e2 = allsky(fn(r.x[:len(c0)], d2), d2["N"], r.x[-1] if var != "CD" else None)
        rows.append({"estimate": name, "variant": f"refitted to ERA5 (Year 1), {var}", "coefficients": "; ".join(f"{x:.4g}" for x in r.x),
                     "train_RMSE_ERA5": float(np.sqrt(np.mean(r.fun ** 2))), "n_train": int(len(r.fun)), "n_par": npar,
                     **score(e2), "q_cool": q(e2)})
rows.append({"estimate": "Proposed law, Eqs. (5)-(6)", "variant": "PV-calibrated, no longwave reference", **score(ev["law"].values),
             "q_cool": q(ev["law"].values)})
T = pd.DataFrame(rows)
T["area_rel_P50"] = Q50 / T["q_cool"]
T.to_csv(os.path.join(WORK, "fair_benchmark.csv"), index=False)
print(T.drop(columns=["coefficients"]).round(4).to_string())
