"""Figs. 10-11: national radiative-cooling potential and dew potential."""
import json
import os

import cartopy.crs as ccrs
import cartopy.feature as cfeature
import matplotlib.pyplot as plt
import numpy as np

from common import save, CAT, FIG, FIG_W2, INK2, SITE_LAT, SITE_LON, WORK, cmap_div, cmap_seq, style

style()
D = np.load(os.path.join(WORK, "national.npz"))
lat, lon = D["lat"], D["lon"]
prc = D["prc"].reshape(5, 12, 65, 37)
clim = prc.mean(0)
irange = prc.max(0) - prc.min(0)
sd = D["prc_sd"].reshape(5, 12, 65, 37).mean(0)
PC = ccrs.PlateCarree()
# Thailand land mask from Natural Earth (admin-0, 50 m)
import cartopy.io.shapereader as shpreader
import shapely
from shapely.ops import unary_union
thai = unary_union([r.geometry for r in shpreader.Reader(shpreader.natural_earth("50m", "cultural", "admin_0_countries")).records()
                    if r.attributes["ADM0_A3"] == "THA"])
LON, LAT = np.meshgrid(lon, lat)
TH = shapely.contains_xy(thai.buffer(0.125), LON, LAT)
mask = lambda a: np.where(TH, a, np.nan)
land = cfeature.NaturalEarthFeature("physical", "land", "50m")


def base(ax):
    ax.add_feature(cfeature.LAND.with_scale("50m"), facecolor="#f0efec", zorder=0)
    ax.add_feature(cfeature.BORDERS.with_scale("50m"), lw=0.4, edgecolor="#52514e")
    ax.add_feature(cfeature.COASTLINE.with_scale("50m"), lw=0.4, edgecolor="#52514e")
    ax.set_extent([97, 106, 5, 21], crs=PC)
    ax.plot(SITE_LON, SITE_LAT, marker="*", ms=6, mfc=CAT[1], mec="white", mew=0.5, transform=PC)


# ---------------- Fig. 10: monthly climatology ----------------
mn = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
fig, axs = plt.subplots(2, 6, figsize=(FIG_W2, 4.4), subplot_kw={"projection": PC})
vmin, vmax = np.nanpercentile(mask(clim), 0.5), np.nanpercentile(mask(clim), 99.5)
for m, ax in enumerate(axs.flat):
    pc = ax.pcolormesh(lon, lat, mask(clim[m]), cmap=cmap_seq(), vmin=vmin, vmax=vmax, shading="nearest", transform=PC)
    base(ax)
    ax.set_title(mn[m], fontsize=7.5, pad=2)
cb = fig.colorbar(pc, ax=axs, orientation="horizontal", fraction=0.04, pad=0.03, shrink=0.6)
cb.set_label(r"Nocturnal mean radiative-cooling potential, $P_{rc}$ (W m$^{-2}$), 2021–2025", fontsize=7)
cb.ax.tick_params(labelsize=7)
save(fig, "FigS2_Prc_monthly")

# ---------------- Fig. 11: annual P_rc, uncertainty, dew potential ----------------
ann = clim.mean(0)
dq = D["dew_qm"].mean(0)
dr = D["dew_raw"].mean(0)
fig, axs = plt.subplots(1, 5, figsize=(FIG_W2, 3.1), subplot_kw={"projection": PC}, gridspec_kw={"wspace": 0.25})
items = [(ann, cmap_seq(), None, r"Annual mean $P_{rc}$" + "\n" + r"(W m$^{-2}$)"),
         (np.mean(irange, 0), cmap_seq(), None, "Interannual range of\nmonthly $P_{rc}$ (W m$^{-2}$)"),
         (sd.mean(0), cmap_seq(), None, "Posterior SD of\nmonthly $P_{rc}$ (W m$^{-2}$)"),
         (dq, cmap_seq(), None, "Dew hours yr$^{-1}$,\nmapped humidity"),
         (dq - dr, cmap_div(), "div", "Dew hours yr$^{-1}$,\nmapped − raw")]
for i, (ax, (val, cm, kind, lab)) in enumerate(zip(axs, items)):
    val = mask(val)
    if kind == "div":
        lim = np.nanpercentile(np.abs(val), 99)
        pc = ax.pcolormesh(lon, lat, val, cmap=cm, vmin=-lim, vmax=lim, shading="nearest", transform=PC)
    else:
        pc = ax.pcolormesh(lon, lat, val, cmap=cm, shading="nearest", transform=PC)
    base(ax)
    cb = fig.colorbar(pc, ax=ax, orientation="horizontal", fraction=0.05, pad=0.04)
    cb.set_label(lab, fontsize=7)
    cb.ax.tick_params(labelsize=7)
    ax.text(0.0, 1.03, f"({'abcde'[i]})", transform=ax.transAxes, fontsize=8, fontweight="bold")
save(fig, "Fig9_national_summary")

# national statistics (land and sea cells together; Thailand land mask from Natural Earth is not used)
annT, climT = mask(ann), mask(clim)
s = {"n_thai_cells": int(TH.sum()), "site_cell_annual_Prc": float(ann[4, 12]), "domain_annual_Prc_p10_p50_p90": np.nanpercentile(annT, [10, 50, 90]).tolist(),
     "domain_monthly_Prc_min_max": [float(np.nanmin(climT)), float(np.nanmax(climT))],
     "site_monthly_Prc": clim[:, 4, 12].round(1).tolist(), "north_vs_south": [float(np.nanmean(annT[lat >= 17])), float(np.nanmean(annT[lat <= 10]))],
     "posterior_sd_mean": float(np.nanmean(mask(sd))), "range_mean": float(np.nanmean(mask(irange))),
     "dew_qm_site": float(dq[4, 12]), "dew_raw_site": float(dr[4, 12]),
     "dew_qm_p10_p50_p90": np.nanpercentile(mask(dq), [10, 50, 90]).tolist(),
     "dew_raw_p10_p50_p90": np.nanpercentile(mask(dr), [10, 50, 90]).tolist(),
     "dew_ratio_median": float(np.nanmedian(mask(dq / np.maximum(dr, 1)))),
     "ecl_site_by_month_2026": D["ecl"][-10:, 4, 12].round(3).tolist(), "ecl_months_last": D["ecl_months"][-10:].tolist()}
json.dump(s, open(os.path.join(WORK, "stats_fig_national.json"), "w"), indent=1)
print(json.dumps(s, indent=1))



