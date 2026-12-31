"""Fig. 11: external check of the frozen pooled law against BSRN pyrgeometers (script 39)."""
import json
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from common import CAT, FIG_W2, INK2, WORK, panel, save, style

style()
MT = pd.read_csv(os.path.join(WORK, "bsrn_metrics.csv"))
CV = pd.read_csv(os.path.join(WORK, "bsrn_coverage.csv"))
BT = pd.read_csv(os.path.join(WORK, "bsrn_bootstrap.csv"))
J = json.load(open(os.path.join(WORK, "bsrn_validation.json")))
SITES = ["DAR", "ISH", "COC"]
NAME = {"DAR": "Darwin", "ISH": "Ishigakijima", "COC": "Cocos Island", "station-balanced": "Station-\nbalanced"}
GRP = [("law", "Pooled law (frozen)", CAT[0]), ("published + CD", "Best published formula + CD", CAT[1]),
       ("reference-trained", "Best reference-trained formula", CAT[3]),
       ("PV-calibrated cloud term", "Best formula + PV-calibrated cloud term", CAT[2])]
fig, axs = plt.subplots(2, 2, figsize=(FIG_W2, 5.6))
cols = SITES + ["station-balanced"]
x = np.arange(len(cols))
w = 0.19


def bt(site, q):
    r = BT[(BT["site"] == site) & (BT["quantity"] == q)].iloc[0]
    return r["estimate"], r["q05"], r["q95"]


# (a) RMSE in W m-2 with 90% night-block intervals; CERES on the hours where it is available
ax = axs[0, 0]
for i, (g, lab, c) in enumerate(GRP):
    v = np.array([bt(s, f"RMSE_W, {g}") for s in cols])
    ax.bar(x + (i - 1.5) * w, v[:, 0], w * 0.92, color=c, label=lab)
    ax.errorbar(x + (i - 1.5) * w, v[:, 0], yerr=[v[:, 0] - v[:, 1], v[:, 2] - v[:, 0]], fmt="none", ecolor=INK2, lw=0.7)
for k, mk, lab in (("CERES direct", "D", "CERES SYN1deg used directly (its hours)"), ("ERA5 direct", "o", "ERA5 longwave used directly")):
    ax.plot(x + (0.08 if k == "ERA5 direct" else -0.08), [bt(s, f"RMSE_W, {k}")[0] for s in cols], mk, color="#0b0b0b",
            mfc="#0b0b0b" if mk == "D" else "white", ms=4, label=lab, zorder=5)
ax.set_xticks(x, [NAME[s] for s in cols])
ax.set_ylabel("RMSE of $L^{\\downarrow}$ (W m$^{-2}$)")
ax.grid(axis="y")
panel(ax, "a")

# (b) station-balanced RMSE by sky class (benchmarks fixed to each station's best formula over all hours)
ax = axs[0, 1]
skies = ["clear", "partly cloudy", "overcast"]
for i, (g, lab, c) in enumerate(GRP):
    vals = []
    for sky in skies:
        r = []
        for s in SITES:
            est = "Pooled law (frozen)" if g == "law" else J["best"][s][g]
            m = MT[(MT["site"] == s) & (MT["sky"] == sky) & (MT["subset"] == "all hours") & (MT["estimate"] == est)]
            r.append(float(m["RMSE_W"].iloc[0]))
        vals.append(np.mean(r))
    ax.bar(np.arange(3) + (i - 1.5) * w, vals, w * 0.92, color=c)
ax.set_xticks(np.arange(3), ["Clear", "Partly cloudy", "Overcast"])
ax.set_ylabel("Station-balanced RMSE (W m$^{-2}$)")
ax.grid(axis="y")
panel(ax, "b")

# (c) coverage of the observed emissivity by the uncertainty envelopes
ax = axs[1, 0]
LEV = [("pooled law, 90% coefficient interval", "Pooled law, 90% coefficient interval", CAT[0]),
       ("four-regime law, 90% coefficient interval over regimes", "Four-regime law, 90% interval over regimes", CAT[4]),
       ("sampled identified-set envelope", "Sampled identified-set envelope", CAT[6])]
w3 = 0.26
for i, (lev, lab, c) in enumerate(LEV):
    v = [float(CV[(CV["site"] == s) & (CV["sky"] == "all") & (CV["level"] == lev)]["coverage"].iloc[0]) * 100 for s in SITES]
    v.append(np.mean(v))
    ax.bar(x + (i - 1) * w3, v, w3 * 0.92, color=c, label=lab)
ax.axhline(90, color=INK2, lw=0.8, ls="--")
ax.text(x[0] - 0.45, 91, "90%", ha="left", va="bottom", fontsize=7, color=INK2)
ax.set_xticks(x, [NAME[s] for s in cols])
ax.set_ylim(0, 140)
ax.set_yticks(np.arange(0, 101, 20))
ax.set_ylabel("Hours inside the envelope (%)")
ax.legend(loc="upper center", fontsize=6.5, frameon=False, ncol=1, borderaxespad=0.2)
ax.grid(axis="y")
panel(ax, "c")

# (d) cooling-area error: mean observed over mean predicted cooling potential, minus 1
ax = axs[1, 1]
for i, (g, lab, c) in enumerate(GRP):
    v = np.array([bt(s, f"area_error, {g}") for s in cols]) * 100
    ax.bar(x + (i - 1.5) * w, v[:, 0], w * 0.92, color=c)
    ax.errorbar(x + (i - 1.5) * w, v[:, 0], yerr=[v[:, 0] - v[:, 1], v[:, 2] - v[:, 0]], fmt="none", ecolor=INK2, lw=0.7)
    ax.plot(x[-1] + (i - 1.5) * w, 100 * bt("station-balanced", f"abs_area_error, {g}")[0], "_", color="#0b0b0b", ms=7, mew=1.6,
            label="Mean absolute error over stations" if i == 0 else None)
ax.axhline(0, color=INK2, lw=0.8)
ax.legend(loc="upper right", fontsize=6.5, frameon=False)
ax.set_xticks(x, [NAME[s] for s in cols])
ax.set_ylabel("Cooling-area error (%)")
ax.grid(axis="y")
panel(ax, "d")

h, l = axs[0, 0].get_legend_handles_labels()
fig.legend(h, l, loc="lower center", ncol=3, fontsize=7, frameon=False, bbox_to_anchor=(0.5, -0.005))
fig.tight_layout(rect=(0, 0.07, 1, 1))
save(fig, "Fig11_bsrn")
print("ok")
