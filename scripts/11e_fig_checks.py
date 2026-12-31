"""Fig. 12: independent checks - model comparison, triple collocation, national transfer vs CERES."""
import json
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from common import CAT, FIG_W2, INK2, MUTED, WORK, panel, save, style

style()
mc = pd.read_csv(os.path.join(WORK, "model_comparison.csv"))
ref4 = json.load(open(os.path.join(WORK, "stats_model_comparison.json")))["era5_clr_eps_at_4cm"]
tc = pd.read_csv(os.path.join(WORK, "triple_collocation.csv"))
nat = pd.read_csv(os.path.join(WORK, "second_reference_national.csv"))

fig, axs = plt.subplots(2, 2, figsize=(FIG_W2, 5.2))
lab = [v.split()[0] for v in mc["variant"]]
x = np.arange(len(mc))
ax = axs[0, 0]
ax.bar(x - 0.19, mc["eps_RMSE_ERA5"], 0.36, color=CAT[0], label="against ERA5")
ax.bar(x + 0.19, mc["eps_RMSE_CERES"], 0.36, color=CAT[1], label="against CERES")
ax.set_xticks(x, lab)
ax.set_ylabel("Emissivity RMSE, hold-out period (–)")
ax.grid(axis="y")
panel(ax, "a")
top = mc[["eps_RMSE_ERA5", "eps_RMSE_CERES"]].max(axis=1)
for i, (t, v) in enumerate(zip(top, mc["Tm_forward_RMSE_K"])):
    ax.text(i, t + 0.004, f"{v:.2f} K", ha="center", va="bottom", fontsize=7, color=INK2)
ax.set_ylim(0, top.max() * 1.25)
ax.text(0.99, 0.97, "labels: forward RMSE of $T_m$", transform=ax.transAxes, ha="right", va="top", fontsize=7, color=INK2)
ax.legend(fontsize=7, loc="upper right", bbox_to_anchor=(1.0, 0.9))

ax = axs[0, 1]
ax.bar(x, mc["eps_clr_at_4cm"], 0.6, color=[CAT[0] if v < 0.9 else "#c3c2b7" for v in mc["eps_clr_at_4cm"]])
ax.axhline(ref4, color=CAT[1], lw=1.2, ls="--", label=f"ERA5 clear sky, tcwv ≈ 4 cm ({ref4:.3f})")
ax.set_ylim(0.75, 1.0)
ax.set_xticks(x, lab)
ax.set_ylabel("Implied clear-sky emissivity at 4 cm (–)")
ax.legend(fontsize=7, loc="upper right")
ax.grid(axis="y")
for i, v in enumerate(mc["h_c_at_1ms"]):
    ax.text(i, 0.755, f"$h_c$={v:.0f}", ha="center", va="bottom", fontsize=7, color="white" if mc["eps_clr_at_4cm"][i] < 0.9 else INK2)
panel(ax, "b")

ax = axs[1, 0]
ec = pd.read_csv(os.path.join(WORK, "merra2_collocation.csv"))
g = lambda z, q, c="value": float(ec[(ec["Z"] == z) & (ec["quantity"] == q)][c].iloc[0])
items = [("Proposed law", "ERA5"), ("Proposed law", "CERES"), ("Proposed law", "MERRA-2"), ("Proposed law", "Proposed law"),
         ("Retrieval", "Retrieval")]
vals = [g(z, q) for z, q in items]
lo = [g(z, q) - g(z, q, "q05") for z, q in items]
hi = [g(z, q, "q95") - g(z, q) for z, q in items]
xc = np.arange(len(items))
ax.bar(xc, vals, 0.6, color=[CAT[2], CAT[2], CAT[2], CAT[0], CAT[0]], yerr=[lo, hi],
       error_kw={"elinewidth": 0.6, "capsize": 1.5, "ecolor": INK2}, label="extended collocation")
ax.plot([3, 4], [g("Proposed law", "Z_tc_assuming_independence"), g("Retrieval", "Z_tc_assuming_independence")], "o", mfc="white",
        mec=CAT[1], ms=5, ls="none", label="triple collocation (independence assumed)")
for x, z in [(3, "Proposed law"), (4, "Retrieval")]:
    ax.text(x, vals[x] + hi[x] + 0.0015, f"ρ$_{{ERA5}}$={g(z, 'rho_ERA5_Z'):.2f}", ha="center", fontsize=7, color=INK2)
ax.set_xticks(xc, ["ERA5", "CERES", "MERRA-2", "Proposed law", "Retrieval"])
ax.set_ylabel("Hourly error SD, hold-out period (–)")
ax.set_ylim(0, max(np.array(vals) + np.array(hi)) * 1.25)
ax.legend(fontsize=7, loc="upper left")
ax.grid(axis="y")
panel(ax, "c")

ax = axs[1, 1]
nat = nat.sort_values("lat", ascending=False)
bench_cols = [c for c in nat.columns if c.endswith("+ CD_RMSE")]
best = nat[bench_cols].min(axis=1)
xs = np.arange(len(nat))
ax.bar(xs - 0.19, nat["law_RMSE"], 0.36, color=CAT[0], label="Proposed law")
ax.bar(xs + 0.19, best, 0.36, color=CAT[1], label="Best benchmark + CD")
m2n = pd.read_csv(os.path.join(WORK, "merra2_national.csv")).set_index("site").loc[nat["site"]]
m2best = m2n[[c for c in m2n.columns if c.endswith("+ CD_RMSE")]].min(axis=1)
ax.plot(xs - 0.19, m2n["law_RMSE"], "D", ms=4, mfc="white", mec="#222222", ls="none", label="against MERRA-2")
ax.plot(xs + 0.19, m2best, "D", ms=4, mfc="white", mec="#222222", ls="none")
ax.set_xticks(xs, [{"site": "Study site", "MaeHongSon": "Mae Hong Son", "KhonKaen": "Khon Kaen", "HatYai": "Hat Yai"}.get(s, s) for s in nat["site"]], rotation=35, ha="right")
ax.set_ylabel("RMSE, nocturnal hours 2023–2025 (–)")
ax.set_ylim(0, 0.112)
ax.legend(fontsize=7, loc="upper center", bbox_to_anchor=(0.57, 1.02), ncol=3, columnspacing=0.8, handletextpad=0.4,
          title="bars: against CERES", title_fontsize=7, frameon=False)
ax.grid(axis="y")
panel(ax, "d")
fig.tight_layout(h_pad=1.4, w_pad=1.2)
save(fig, "Fig7_independent_checks")
print("ok")

