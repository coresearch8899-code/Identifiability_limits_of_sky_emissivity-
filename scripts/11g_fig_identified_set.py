"""Fig. 10: identifiability limits and design implications (scripts 35 and 36)."""
import json
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from common import CAT, FIG_W2, INK2, MUTED, WORK, panel, save, style

style()
svd = pd.read_csv(os.path.join(WORK, "ident_svd.csv"))
st = pd.read_csv(os.path.join(WORK, "idset_strata.csv"))
cr = pd.read_csv(os.path.join(WORK, "coverage_risk.csv"))
cd = pd.read_csv(os.path.join(WORK, "cooling_design.csv")).set_index("source")["q_mean"]
ps = json.load(open(os.path.join(WORK, "profile_summary.json")))
ids = json.load(open(os.path.join(WORK, "idset_summary.json")))["idset"]

fig, axs = plt.subplots(2, 2, figsize=(FIG_W2, 5.4))

# (a) information per direction
ax = axs[0, 0]
s2 = svd["s2_ar1_discounted"].values
x = np.arange(1, len(s2) + 1)
ax.bar(x, s2, 0.6, color=[CAT[0] if v > 1 else "#c3c2b7" for v in s2], bottom=1e-4)
ax.axhline(1.0, color=INK2, lw=0.8, ls="--")
ax.set_yscale("log")
ax.set_ylim(1e-4, 1e4)
ax.set_xticks(x)
ax.set_xlabel("Direction in parameter space (ordered)")
ax.set_ylabel("Data information / prior information (–)")
ax.text(12.4, 1.4, "prior = data", ha="right", va="bottom", fontsize=7, color=INK2)
lab = {"eps_m": "ε$_m$", "log_C": "C", "a_h": "a$_h$", "b_h": "b$_h$", "n_h": "n$_h$", "mu_a": "μ$_a$", "delta_s": "δ$_s$",
       "f_dew": "f$_{dew}$", "c_m": "c$_m$", "p": "p", "kappa": "κ", "mu_b": "μ$_b$"}
for i in (9, 10, 11):
    top = [lab[t.strip()] for t in svd["top_loadings"][i].split(",")[:2]]
    ax.text(x[i], max(s2[i], 1.2e-4) * 2.2, ", ".join(top), ha="center", va="bottom", fontsize=6.5, color=INK2, rotation=90)
ax.grid(axis="y")
panel(ax, "a")

# (b) hourly half-width of the law-free identified set by sky and wind
ax = axs[0, 1]
skies = ["clear", "partly cloudy", "overcast"]
winds = ["calm", "moderate", "windy"]
for j, w in enumerate(winds):
    vals = [float(st[(st["sky"] == s) & (st["wind"] == w)]["half_median"].iloc[0]) for s in skies]
    ax.bar(np.arange(3) + (j - 1) * 0.26, vals, 0.24, color=CAT[j], label=f"{w} (wind tercile)")
ax.set_xticks(np.arange(3), skies)
ax.set_ylabel("Median half-width of hourly set (–)")
ax.legend(fontsize=7, loc="upper right")
ax.grid(axis="y")
panel(ax, "b")

# (c) coverage-risk
ax = axs[1, 0]
ax.plot(100 * cr["retained"], cr["synth_RMSE"], "-o", color=CAT[0], ms=4, lw=1.6, label="retrieval vs synthetic truth")
for k, (nm, c) in enumerate([("ERA5", CAT[1]), ("CERES", CAT[2]), ("MERRA-2", CAT[3])]):
    ax.plot(100 * cr["retained"], cr[f"law_RMSE_{nm}"], "-", color=c, lw=1.2, label=f"law vs {nm} (real hours)")
ax.set_xlabel("Hours retained, smallest half-width first (%)")
ax.set_ylabel("Emissivity RMSE (–)")
ax.set_ylim(0, 0.068)
ax.legend(fontsize=6.5, loc="upper center", ncol=2)
ax.grid()
panel(ax, "c")

# (d) radiative-cooling potential: posterior interval against identified sets
ax = axs[1, 1]
sets = json.load(open(os.path.join(WORK, "idlim_sets.json")))       # direct cooling-potential extremes (script 40)
rows = [("Posterior P05–P95 (law)", cd["law, posterior P05"], cd["law, posterior P95"], CAT[0]),
        ("Likelihood set", sets["likelihood"]["q_min"], sets["likelihood"]["q_max"], CAT[1]),
        ("Tolerance set (+0.05 K)", sets["tolerance_0.05"]["q_min"], sets["tolerance_0.05"]["q_max"], CAT[2]),
        ("Physical bounds only", cd["identified set, lower"], cd["identified set, upper"], "#c3c2b7")]
for i, (nm, a, b, c) in enumerate(rows):
    ax.plot([a, b], [i, i], color=c, lw=5, solid_capstyle="butt")
    ax.text(b + 3, i, f"{a:.0f}–{b:.0f}", va="center", fontsize=7, color=INK2)
yr = len(rows)
for k, (nm, mk) in enumerate([("ERA5", "s"), ("CERES", "D"), ("MERRA-2", "^"), ("best classical + CD", "x")]):
    ax.plot(cd[nm], yr + 0.1 * (k % 2), mk, color=INK2, mfc="white" if mk != "x" else INK2, ms=6, ls="none", label=nm)
ax.axvline(cd["law, posterior P50"], color=MUTED, lw=0.8, ls=":")
ax.set_yticks(list(range(yr)) + [yr], [r[0] for r in rows] + ["References"])
ax.set_xlabel("Mean nocturnal cooling potential, hold-out (W m$^{-2}$)")
ax.set_xlim(20, 190)
ax.legend(fontsize=6.5, loc="upper right", ncol=2, bbox_to_anchor=(1.0, 1.0))
ax.set_ylim(-0.6, yr + 1.3)
ax.grid(axis="x")
panel(ax, "d")

fig.tight_layout()
save(fig, "Fig10_identified_sets")
