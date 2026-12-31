"""Figs. 1, 3 and 4: study area and climate, monsoon regimes, nocturnal module behaviour."""
import json
import os

import cartopy.crs as ccrs
import cartopy.feature as cfeature
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from common import (save, CAT, FIG, FIG_W2, INK2, MUTED, REGIME_NAMES, SITE_LAT, SITE_LON, WORK, cmap_seq,
                    panel, style)

style()
hr = pd.read_pickle(os.path.join(WORK, "hourly.pkl"))
tcwv = np.load(os.path.join(WORK, "tcwv_TH.npy"), mmap_mode="r")
tt = pd.DatetimeIndex(np.load(os.path.join(WORK, "tcwv_TH_time.npy")))
lat = np.arange(21.0, 4.99, -0.25)
lon = np.arange(97.0, 106.01, 0.25)
lt = hr.index + pd.Timedelta(hours=7)
night = hr[hr["night"] & hr["valid"]]
nm = (night.index + pd.Timedelta(hours=7)).month

# ---------------- Fig. 1 ----------------
fig = plt.figure(figsize=(FIG_W2, 3.6))
ax = fig.add_axes([0.0, 0.08, 0.30, 0.86], projection=ccrs.PlateCarree())
sel = (tt.year >= 2021) & (tt.year <= 2025) & (((tt.hour + 7) % 24 >= 19) | ((tt.hour + 7) % 24 <= 5))
wmean = np.asarray(tcwv[np.flatnonzero(sel)[::3]]).mean(0)
pc = ax.pcolormesh(lon, lat, wmean, cmap=cmap_seq(), shading="nearest", transform=ccrs.PlateCarree())
ax.add_feature(cfeature.BORDERS.with_scale("50m"), lw=0.5, edgecolor="#52514e")
ax.add_feature(cfeature.COASTLINE.with_scale("50m"), lw=0.5, edgecolor="#52514e")
ax.plot(SITE_LON, SITE_LAT, marker="*", ms=10, mfc=CAT[1], mec="white", mew=0.8, transform=ccrs.PlateCarree())
ax.text(SITE_LON + 0.4, SITE_LAT + 0.3, "Site", fontsize=7, color="#0b0b0b", transform=ccrs.PlateCarree())
ax.add_patch(plt.Rectangle((99.5, 19.5), 1, 1, fill=False, ec=CAT[1], lw=0.8, transform=ccrs.PlateCarree()))
ax.set_extent([97, 106, 5, 21])
gl = ax.gridlines(draw_labels=True, lw=0.3, color="#e1e0d9")
gl.top_labels = gl.right_labels = False
gl.xlocator = __import__("matplotlib.ticker", fromlist=["FixedLocator"]).FixedLocator([98, 101, 104])
gl.ylocator = __import__("matplotlib.ticker", fromlist=["FixedLocator"]).FixedLocator([6, 9, 12, 15, 18, 21])
gl.xlabel_style = gl.ylabel_style = {"size": 6.5, "color": INK2}
cb = fig.colorbar(pc, ax=ax, orientation="horizontal", fraction=0.04, pad=0.06, shrink=0.9)
cb.set_label("Nocturnal mean tcwv, 2021–2025 (cm)", fontsize=7)
cb.ax.tick_params(labelsize=7)
ax.text(0.0, 1.02, "(a)", transform=ax.transAxes, fontsize=8, fontweight="bold")

mon = np.arange(1, 13)
lab = ["J", "F", "M", "A", "M", "J", "J", "A", "S", "O", "N", "D"]
ax2 = fig.add_axes([0.39, 0.58, 0.26, 0.36])
for c, col, name in [("Ta", CAT[0], "$T_a$"), ("Tm", CAT[1], "$T_m$"), ("Td", CAT[2], "$T_d$")]:
    g = night[c].groupby(nm)
    ax2.plot(mon, g.mean().reindex(mon), color=col, lw=1.4, marker="o", ms=3, label=name)
ax2.legend(loc="lower center", ncol=3, fontsize=7)
ax2.set_xticks(mon, lab)
ax2.set_ylabel("Nocturnal mean (°C)")
ax2.grid(axis="y")
panel(ax2, "b")

ax3 = fig.add_axes([0.39, 0.10, 0.26, 0.34])
dd = (night["Tm"] - night["Ta"]).groupby(nm)
q = dd.quantile([0.1, 0.5, 0.9]).unstack().reindex(mon)
ax3.fill_between(mon, q[0.1], q[0.9], color=CAT[0], alpha=0.18, lw=0)
ax3.plot(mon, q[0.5], color=CAT[0], lw=1.4, marker="o", ms=3)
ax3.axhline(0, color=MUTED, lw=0.6)
ax3.set_xticks(mon, lab)
ax3.set_ylabel("$T_m - T_a$ (K)")
ax3.grid(axis="y")
panel(ax3, "c")

ax4 = fig.add_axes([0.74, 0.58, 0.25, 0.36])
g = night.groupby(nm)
ax4.bar(mon, g["tcwv"].mean().reindex(mon), color=CAT[0], width=0.7)
ax4.set_xticks(mon, lab)
ax4.set_ylabel("tcwv (cm)")
ax4.grid(axis="y")
panel(ax4, "d")
ax5 = fig.add_axes([0.74, 0.10, 0.25, 0.34])
ax5.bar(mon, g["tcc"].mean().reindex(mon), color=CAT[2], width=0.7)
ax5.set_xticks(mon, lab)
ax5.set_ylabel("Total cloud fraction (–)")
ax5.set_ylim(0, 1)
ax5.grid(axis="y")
panel(ax5, "e")
save(fig, "Fig2_site_climate")

# ---------------- Fig. 3 ----------------
rg = json.load(open(os.path.join(WORK, "stats_regimes.json")))
daily = pd.read_pickle(os.path.join(WORK, "regimes_daily.pkl"))
fig, axs = plt.subplots(1, 3, figsize=(FIG_W2, 2.5), gridspec_kw={"width_ratios": [0.8, 1.3, 1.1]})
ks = sorted(int(k) for k in rg["bic"])
b = np.array([rg["bic"][str(k)] for k in ks])
axs[0].plot(ks, b / 1e3, color=CAT[0], marker="o", ms=3.5)
axs[0].plot(rg["K"], rg["bic"][str(rg["K"])] / 1e3, marker="o", ms=7, mfc="none", mec=CAT[1], mew=1.2)
axs[0].set_xlabel("Number of regimes, $K$")
axs[0].set_ylabel("BIC (×10$^3$)")
axs[0].grid(axis="y")
panel(axs[0], "a")
cnt = daily.groupby([daily.index.month, "regime"]).size().unstack(fill_value=0)
frac = cnt.div(cnt.sum(1), axis=0)
bottom = np.zeros(12)
for r in range(rg["K"]):
    v = frac.get(r, pd.Series(0, index=frac.index)).reindex(mon, fill_value=0).values
    axs[1].bar(mon, v, bottom=bottom, color=CAT[r], width=0.8, edgecolor="white", lw=0.6, label=REGIME_NAMES[r])
    bottom += v
axs[1].set_xticks(mon, lab)
axs[1].set_ylabel("Fraction of days (–)")
axs[1].set_ylim(0, 1)
axs[1].legend(ncol=2, fontsize=7, loc="upper center", bbox_to_anchor=(0.5, -0.13))
panel(axs[1], "b")
for r in range(rg["K"]):
    s = daily[daily["regime"] == r]
    axs[2].scatter(s["tcwv"], s["tcc"], s=4, color=CAT[r], alpha=0.45, lw=0)
    axs[2].scatter(s["tcwv"].mean(), s["tcc"].mean(), s=40, color=CAT[r], edgecolor="white", lw=1.0, zorder=3)
    axs[2].annotate(f"R{r + 1}", (s["tcwv"].mean(), s["tcc"].mean()), xytext=(5, 4), textcoords="offset points",
                    fontsize=7, fontweight="bold", color=INK2)
axs[2].set_xlabel("Daily mean tcwv (cm)")
axs[2].set_ylabel("Daily mean cloud fraction (–)")
axs[2].grid()
panel(axs[2], "c")
fig.tight_layout(w_pad=1.2)
save(fig, "FigS1_regimes")

# ---------------- Fig. 4 ----------------
u = hr[hr["use"]].copy()
u["dT"] = u["Tm"] - u["Ta"]
fig, axs = plt.subplots(1, 3, figsize=(FIG_W2, 2.4))
bins = np.linspace(0, 1, 11)
wq = pd.qcut(u["tcwv"], 3, labels=["dry tercile", "middle tercile", "moist tercile"])
for i, (name, s) in enumerate(u.groupby(wq, observed=True)):
    m = s.groupby(pd.cut(s["tcc"], bins), observed=True)["dT"].median()
    axs[0].plot(0.5 * (bins[1:] + bins[:-1])[:len(m)], m.values, color=CAT[i], marker="o", ms=3, label=f"tcwv {name}")
axs[0].axhline(0, color=MUTED, lw=0.6)
axs[0].set_xlabel("ERA5 total cloud fraction (–)")
axs[0].set_ylabel("Median $T_m - T_a$ (K)")
axs[0].legend(fontsize=7)
axs[0].grid(axis="y")
panel(axs[0], "a")
vb = np.arange(0, 4.01, 0.5)
clear = u[u["tcc"] < 0.3]
for i, (name, s) in enumerate(clear.groupby(pd.qcut(clear["tcwv"], 3, labels=["dry", "middle", "moist"]), observed=True)):
    m = s.groupby(pd.cut(s["v"], vb), observed=True)["dT"].median()
    axs[1].plot(0.5 * (vb[1:] + vb[:-1])[:len(m)], m.values, color=CAT[i], marker="o", ms=3, label=f"{name} tcwv")
axs[1].axhline(0, color=MUTED, lw=0.6)
axs[1].set_xlabel("Rooftop wind speed (m s$^{-1}$)")
axs[1].set_ylabel("Median $T_m - T_a$ (K), tcc < 0.3")
axs[1].legend(fontsize=7)
axs[1].grid(axis="y")
panel(axs[1], "b")
nmu = (u.index + pd.Timedelta(hours=7)).month
below = (u["Tm"] < u["Td"]).groupby(nmu).mean().reindex(mon)
axs[2].bar(mon, 100 * below.values, color=CAT[0], width=0.7)
axs[2].set_xticks(mon, lab)
axs[2].set_ylabel("Hours with $T_m < T_d$ (%)")
axs[2].grid(axis="y")
panel(axs[2], "c")
fig.tight_layout(w_pad=1.2)
save(fig, "Fig3_nocturnal")
json.dump({"share_below_dew": float((u["Tm"] < u["Td"]).mean()), "median_dT": float(u["dT"].median()),
           "median_dT_clear": float(u.loc[u["tcc"] < 0.1, "dT"].median()),
           "median_dT_overcast": float(u.loc[u["tcc"] > 0.9, "dT"].median()),
           "below_dew_by_month": below.round(3).to_dict()},
          open(os.path.join(WORK, "stats_fig_data.json"), "w"), indent=1)
print("ok")


