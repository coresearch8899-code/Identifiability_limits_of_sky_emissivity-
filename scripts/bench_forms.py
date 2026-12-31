"""Classical clear-sky emissivity formulas of Table 2 (functional forms with coefficient vectors) and the all-sky combinations,
shared by 38_fair_benchmark.py and 39_bsrn_validation.py. Inputs: d = {"T": air temperature (K), "e": vapour pressure (hPa)}."""
import numpy as np

from common import SIGMA

FORMS = {   # name: (clear-sky function of (coefficients, inputs), published coefficients)
    "Brunt (1932)": (lambda c, d: c[0] + c[1] * np.sqrt(d["e"]), [0.52, 0.065]),
    "Swinbank (1963)": (lambda c, d: c[0] * 1e-6 * d["T"] ** 2, [9.365]),
    "Idso and Jackson (1969)": (lambda c, d: 1 - c[0] * np.exp(-c[1] * 1e-4 * (273.0 - d["T"]) ** 2), [0.261, 7.77]),
    "Brutsaert (1975)": (lambda c, d: c[0] * (d["e"] / d["T"]) ** c[1], [1.24, 1 / 7]),
    "Prata (1996)": (lambda c, d: 1 - (1 + 46.5 * d["e"] / d["T"]) *
                     np.exp(-np.sqrt(np.clip(c[0] + c[1] * 46.5 * d["e"] / d["T"], 1e-6, None))), [1.2, 3.0]),
    "Dilley and O'Brien (1998)": (lambda c, d: (c[0] + c[1] * (d["T"] / 273.16) ** 6 + c[2] * np.sqrt(465 * d["e"] / d["T"] / 25))
                                  / (SIGMA * d["T"] ** 4), [59.38, 113.7, 96.96])}


def allsky(clr, N, p=None):
    """Crawford-Duchon correction N + (1 - N) eps_clr, or with a fitted cloud exponent p."""
    if p is None:
        return N + (1 - N) * clr
    Np = np.clip(N, 1e-6, 1) ** p
    return clr * (1 - Np) + Np
