"""Graphical abstract (Elsevier: landscape, ~5:2, readable at small size)."""
from common import ROOT  # noqa: E402  package-relative paths
import json
import os

import cartopy.crs as ccrs
import cartopy.feature as cfeature
import cartopy.io.shapereader as shpreader
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shapely
from matplotlib.patches import FancyArrowPatch, Polygon
from shapely.ops import unary_union

from common import CAT, INK, INK2, WORK, cmap_seq, save, style

style()
S = json.load(open(os.path.join(ROOT, 'tables', 'summary.json')))
law, best = S["val_fwd"]["Proposed law, Eqs. (5)-(6)"], S["val_fwd"][S["stats_validation_fwd"]["best_benchmark"]]
D = np.load(os.path.join(WORK, "national.npz"))
lat, lon = D["lat"], D["lon"]
ann = D["prc"].reshape(5, 12, 65, 37).mean((0, 1))
thai = unary_union([r.geometry for r in shpreader.Reader(shpreader.natural_earth("50m", "cultural", "admin_0_countries")).records()
                    if r.attributes["ADM0_A3"] == "THA"])
LON, LAT = np.meshgrid(lon, lat)
ann = np.where(shapely.contains_xy(thai.buffer(0.125), LON, LAT), ann, np.nan)

fig = plt.figure(figsize=(7.48, 3.0))
# --- panel 1: concept ---
a1 = fig.add_axes([0.0, 0.0, 0.36, 1.0])
a1.set_xlim(0, 10)
a1.set_ylim(0, 10)
a1.axis("off")
a1.text(5, 9.4, "Night-time PV module temperature and the sky", ha="center", fontsize=8, fontweight="bold", color=INK)
a1.add_patch(Polygon([[1.5, 3.2], [8.5, 4.2], [8.5, 4.6], [1.5, 3.6]], closed=True, fc="#256abf", ec="#184f95"))
a1.plot([0.8, 9.2], [2.6, 2.6], color="#898781", lw=2)
a1.text(5, 2.0, "roof deck", ha="center", fontsize=7, color=INK2)
for x0, lab, col in [(1.6, "$L^{\\downarrow}=\\varepsilon_{sky}\\sigma T_a^4$", CAT[1]), (6.6, "$\\varepsilon_m\\sigma T_s^4$", CAT[0])]:
    up = col == CAT[0]
    a1.add_patch(FancyArrowPatch((x0, 7.6 if not up else 4.6), (x0, 4.1 if not up else 7.6), arrowstyle="-|>",
                                 mutation_scale=10, lw=1.4, color=col))
    a1.text(x0 + 0.25, 7.9, lab, ha="left", fontsize=7.5, color=col)
a1.annotate("", xy=(9.3, 5.6), xytext=(7.3, 5.6), arrowprops={"arrowstyle": "-|>", "color": CAT[2], "lw": 1.2})
a1.text(9.3, 6.0, "$h_c(v)$", ha="right", fontsize=7.5, color=CAT[2])
a1.text(5, 0.6, "Bayesian energy balance + Kalman smoother\n224,640 five-minute records, 4 monsoon regimes",
        ha="center", fontsize=7, color=INK2)
# --- panel 2: key numbers ---
a2 = fig.add_axes([0.37, 0.08, 0.28, 0.84])
a2.axis("off")
SR = pd.read_csv(os.path.join(WORK, "second_reference_site.csv")).set_index("estimate")
a2.text(0.5, 0.98, "PV-calibrated sky-emissivity law", ha="center", va="top", fontsize=8, fontweight="bold", color=INK)
items = [(f"{law['RMSE']:.3f} / {SR.loc['Proposed law', 'h_RMSE_CERES']:.3f}",
          "emissivity RMSE vs ERA5 / CERES\n(best of 6 published: " + f"{best['RMSE']:.3f} / "
          f"{SR.loc['Best benchmark (Swinbank + CD)', 'h_RMSE_CERES']:.3f})"),
         (f"{100 * law['SS']:.0f}%", "lower all-sky RMSE than the best\nbenchmark (vs ERA5, hold-out period)"),
         (f"{law['MBE']:+.3f} / {SR.loc['Proposed law', 'h_MBE_CERES']:+.3f}",
          "law bias vs ERA5 / CERES\n(hold-out period)")]
for i, (big, small) in enumerate(items):
    y = 0.80 - i * 0.29
    a2.text(0.5, y, big, ha="center", va="top", fontsize=15, fontweight="bold", color=CAT[0])
    a2.text(0.5, y - 0.12, small, ha="center", va="top", fontsize=7, color=INK2)
a2.text(0.5, -0.02, "agreement with reference products,\nnot absolute accuracy", ha="center", va="top", fontsize=6.5, style="italic", color=INK2)
# --- panel 3: map ---
a3 = fig.add_axes([0.68, 0.06, 0.30, 0.84], projection=ccrs.PlateCarree())
pc = a3.pcolormesh(lon, lat, ann, cmap=cmap_seq(), shading="nearest", transform=ccrs.PlateCarree())
a3.add_feature(cfeature.LAND.with_scale("50m"), facecolor="#f0efec", zorder=0)
a3.add_feature(cfeature.BORDERS.with_scale("50m"), lw=0.4, edgecolor="#52514e")
a3.add_feature(cfeature.COASTLINE.with_scale("50m"), lw=0.4, edgecolor="#52514e")
a3.set_extent([97, 106, 5, 21])
a3.set_title("Night-time radiative-cooling\npotential of Thailand", fontsize=8, fontweight="bold", color=INK, pad=3)
cb = fig.colorbar(pc, ax=a3, fraction=0.05, pad=0.02)
cb.set_label("W m$^{-2}$ (2021–2025)", fontsize=7)
cb.ax.tick_params(labelsize=7)
save(fig, "Graphical_abstract")
print("ok")

