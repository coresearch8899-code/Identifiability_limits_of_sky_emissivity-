"""Fig. 1: methodological framework (flow diagram), with the section of the manuscript for each step."""
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

from common import save, CAT, FIG_W2, INK, INK2, style

style()
fig, ax = plt.subplots(figsize=(FIG_W2, 5.1))
ax.set_xlim(0, 103)
ax.set_ylim(-16, 50)
ax.axis("off")

FILL = {"data": "#cde2fb", "proc": "#f7f6f2", "model": "#fde3d6", "ident": "#eae6fb", "out": "#d3f0e4"}
EDGE = {"data": CAT[0], "proc": "#c3c2b7", "model": CAT[1], "ident": CAT[6], "out": CAT[2]}


def box(x, y, w, h, title, body, kind):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.25,rounding_size=1.2",
                                fc=FILL[kind], ec=EDGE[kind], lw=0.8))
    ax.text(x + w / 2, y + h - 1.6, title, ha="center", va="top", fontsize=7.2, fontweight="bold", color=INK)
    ax.text(x + w / 2, y + h - 4.6, body, ha="center", va="top", fontsize=6.8, color=INK2, linespacing=1.25)


def arrow(x1, y1, x2, y2):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>", mutation_scale=8, lw=0.8, color=INK2))


# row 1: data
box(1, 38, 30, 11, "Rooftop station (5 min)", "$T_m$, $T_a$, RH, $p$, $v$, GHI, POA\n1 Sep 2024 – 20 Oct 2026\nno longwave measurement", "data")
box(35, 38, 30, 11, "ERA5 inputs (1 h)", "tcwv, tcc, lcc, $T_{2m}$, $T_{d,2m}$, tp\n$T$, $u$, $v$ at 500–1000 hPa\nsite box and Thailand domain", "data")
box(69, 38, 30, 11, "Longwave references", "ERA5, CERES SYN1deg, MERRA-2;\nBSRN pyrgeometers (3 stations)\nnot used in calibration", "data")
# row 2: estimation
box(1, 19, 30, 15, "Pre-processing (Sec. 2.1)", "clock and $F_s$ check, SZA > 100°\nrain screen, dew-point mapping\n$dT_m/dt$; monsoon regimes\n(Gaussian mixture, $K$ = 4)", "proc")
box(35, 19, 30, 15, "Stage 1: Bayesian fit (Sec. 2.2–2.4)", "module energy balance, Eqs. (1)–(4)\nemissivity law, Eqs. (5)–(7)\nNUTS posterior, Eq. (9); recovery\nand end-to-end synthetic tests", "model")
box(69, 19, 30, 15, "Stage 2: retrieval (Sec. 2.5)", "state [$T_m$, $\\delta\\varepsilon$], Eq. (8), 5 min\nEKF + RTS smoother\nhourly $\\hat\\varepsilon_{sky}(t)$ with\nrecalibrated intervals", "model")
# row 3: outputs
box(1, 1, 30, 14, "Design implications (Sec. 2.8)", "cooling potential $P_{rc}$ and\nrelative cooling area:\nposterior vs identified set;\nmeasurement requirements", "out")
box(35, 1, 30, 14, "Identifiability (Sec. 2.8)", "SVD of prior-scaled Jacobian\nlaw-free and profile-likelihood\nidentified sets (χ², bootstrap)\nvalue of external information", "ident")
box(69, 1, 30, 14, "Evaluation (Sec. 2.6–2.7)", "agreement with three references,\nsix benchmarks, ablations,\nnine-cell transfer check,\nBSRN check of the frozen law", "out")

for x in (16, 50):
    arrow(x, 38, x, 34.6)
arrow(31.3, 26.5, 34.7, 26.5)       # pre-processing -> stage 1
arrow(65.3, 26.5, 68.7, 26.5)       # stage 1 -> stage 2
arrow(50, 19, 50, 15.4)             # stage 1 -> identifiability
arrow(84, 19, 84, 15.4)             # stage 2 -> evaluation
arrow(34.7, 8, 31.3, 8)           # identifiability -> design
# row 4: limits that fit accuracy, data volume and measurement do not remove
box(35, -15, 30, 13, "Limits of identification (Sec. 3.8)", "RMSE tolerance $\\delta$ 0.001–0.05 K\nnights used 10–100%\noffset × convection accuracy grid\nhypotheses fixed before the runs", "ident")
arrow(50, 1, 50, -1.6)              # identifiability -> limits
ax.plot([34.7, 16], [-8.5, -8.5], color=INK2, lw=0.8)              # limits -> design
arrow(16, -8.5, 16, 0.6)
ax.plot([99.3, 101.6, 101.6], [44, 44, 8], color=INK2, lw=0.8)   # references -> evaluation, along the right margin
arrow(101.6, 8, 99.4, 8)
save(fig, "Fig1_framework")
print("ok")
