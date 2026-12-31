"""Fig. 12: limits that temperature accuracy, data volume and measurement accuracy leave on the emissivity level (script 40)."""
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from common import CAT, FIG_W2, INK2, SEQ_BLUE, WORK, panel, save, style

style()
TOL = pd.read_csv(os.path.join(WORK, "idlim_tolerance.csv"))
VR = pd.read_csv(os.path.join(WORK, "idlim_datavolume_runs.csv"))
VA = pd.read_csv(os.path.join(WORK, "idlim_datavolume.csv"))
GR = pd.read_csv(os.path.join(WORK, "idlim_grid.csv"))
TAU = 0.02
fig, axs = plt.subplots(2, 2, figsize=(FIG_W2, 5.6))

# (a) range of the hold-out mean emissivity against the allowed rise of the temperature RMSE
ax = axs[0, 0]
for (d, lab), c, mk in zip((("Y1->Y2", "Train Year 1, evaluate Year 2"), ("Y2->Y1", "Train Year 2, evaluate Year 1")), CAT[:2], "os"):
    g = TOL[TOL["direction"] == d]
    ax.plot(g["delta_K"], g["W_eps"], "-", marker=mk, color=c, lw=2, ms=4.5, label=lab)
ax.axhline(TAU, color=INK2, lw=0.8, ls="--")
ax.text(0.00105, TAU + 0.004, "τ = 0.02", fontsize=7, color=INK2, va="bottom")
for x_, lab in ((0.0024, "bootstrap"), (0.0077, "χ²")):
    ax.axvline(x_, color="#c3c2bc", lw=0.8, zorder=0)
    ax.text(x_ * 1.05, 0.005, lab, fontsize=6.5, color=INK2, rotation=90, va="bottom")
ax.set_xscale("log")
ax.set_xlabel("Allowed rise of temperature RMSE above the minimum, δ (K)")
ax.set_ylabel("Range of hold-out mean ε$_{sky}$ (–)")
ax.set_ylim(0, 0.2)
ax.legend(loc="upper left", fontsize=6.5, frameon=False)
ax.grid(axis="y")
panel(ax, "a")

# (b) hold-out temperature RMSE of the best member against the share of Year 1 nights used
fr = np.array(sorted(VA["fraction"].unique())) * 100
for ax_i, (col, ylab, lt) in enumerate([("holdout_rmse_K", "Hold-out temperature RMSE (K)", "b"),
                                         ("W_lik", "Range of hold-out mean ε$_{sky}$ (–)", "c")]):
    ax = axs[0, 1] if ax_i == 0 else axs[1, 0]
    for sch, c, off in (("random", CAT[0], -1.2), ("stratified", CAT[2], 1.2)):
        g = VA[VA["scheme"] == sch].sort_values("fraction")
        ax.errorbar(fr + off, g[f"{col}_median"], yerr=[g[f"{col}_median"] - g[f"{col}_p10"], g[f"{col}_p90"] - g[f"{col}_median"]],
                    fmt="-o", color=c, ms=4, lw=2, elinewidth=0.8, capsize=2,
                    label=("Random night blocks" if sch == "random" else "Stratified by cloud, wind, water vapour")
                    + (", likelihood set" if ax_i == 1 else ""))
    if ax_i == 1:
        g = VA[VA["scheme"] == "random"].sort_values("fraction")
        ax.plot(fr, g["W_tol0.05_median"], "--", color=CAT[3], lw=2, label="Tolerance set (+0.05 K), random")
        ax.axhline(TAU, color=INK2, lw=0.8, ls="--")
        ax.set_ylim(0, 0.22)
        ax.text(fr[0], TAU + 0.004, "τ = 0.02", fontsize=7, color=INK2, va="bottom")
    ax.set_xticks(fr, [f"{v:.0f}" for v in fr])
    ax.set_xlabel("Year 1 nights used for calibration (%)")
    ax.set_ylabel(ylab)
    ax.legend(loc="upper right" if ax_i == 0 else "center right", fontsize=6.5, frameon=False)
    ax.grid(axis="y")
    panel(ax, lt)

# (d) design-area half-range against the accuracy of sensor offset and convection (posterior-mean centre)
ax = axs[1, 1]
g = GR[(GR["centre"] == "posterior mean") & GR["ds_acc_K"].notna() & GR["hc_acc"].notna()]
P = g.pivot_table(index="ds_acc_K", columns="hc_acc", values="area_half_range_rel") * 100
cmap = plt.matplotlib.colors.ListedColormap(SEQ_BLUE)
norm = plt.matplotlib.colors.BoundaryNorm([0, 10, 15, 20, 25, 30, 35, 40], cmap.N)
im = ax.imshow(P.values, cmap=cmap, norm=norm, origin="lower", aspect="auto")
for i in range(P.shape[0]):
    for j in range(P.shape[1]):
        v = P.values[i, j]
        ax.text(j, i, f"{v:.0f}", ha="center", va="center", fontsize=6.5, color="white" if v >= 25 else "#0b0b0b")
ax.set_xticks(range(P.shape[1]), [f"±{100 * c:.0f}" for c in P.columns])
ax.set_yticks(range(P.shape[0]), [f"±{r:g}" for r in P.index])
ax.set_xlabel("Convective coefficient known to (%)")
ax.set_ylabel("Sensor offset known to (K)")
cb = fig.colorbar(im, ax=ax, fraction=0.05, pad=0.02)
cb.set_label("Design-area half-range (%)")
cb.outline.set_visible(False)
panel(ax, "d")

fig.tight_layout()
save(fig, "Fig12_limits")
