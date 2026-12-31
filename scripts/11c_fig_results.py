"""Figs. 5-9: posteriors, example nights, validation, clear-sky law, sensitivity."""
import json
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

from common import save, CAT, FIG, FIG_W2, INK2, MUTED, REGIME_NAMES, SIGMA, WORK, esat, panel, style

style()
pf = dict(np.load(os.path.join(WORK, "posterior_fwd.npz")))
pr = dict(np.load(os.path.join(WORK, "posterior_rev.npz")))

# ---------------- Fig. 5: prior versus posterior ----------------
spec = [("eps_m", r"$\varepsilon_m$ (–)", stats.truncnorm((0.78 - 0.85) / 0.03, (0.92 - 0.85) / 0.03, 0.85, 0.03), (0.76, 0.94)),
        ("C", r"$C$ (kJ m$^{-2}$ K$^{-1}$)", stats.lognorm(0.3, scale=11.0), (0, 25)),
        ("a_h", r"$a_h$ (W m$^{-2}$ K$^{-1}$)", stats.truncnorm(-14 / 3, np.inf, 14, 3), (0, 28)),
        ("b_h", r"$b_h$ (W m$^{-3}$ s K$^{-1}$)", stats.truncnorm(-6.8 / 2, np.inf, 6.8, 2), (0, 16)),
        ("n_h", r"$n_h$ (–)", stats.truncnorm(-1.5, 2.0, 0.8, 0.2), (0.45, 1.25)),
        ("p", r"$p$ (–)", stats.truncnorm(-2, 5, 1.5, 0.5), (0.4, 3.0)),
        ("kappa", r"$\kappa$ (K$^{-1}$)", stats.norm(0, 0.01), (-0.03, 0.03)),
        ("c_m", r"$c_m$ (–)", stats.beta(2, 2), (0, 1)),
        ("f_dew", r"$f_{dew}$ (–)", stats.beta(2, 2), (0, 1)),
        ("delta_s", r"$\delta_s$ (K)", stats.norm(0.3, 0.3), (-0.8, 1.4))]
fig, axs = plt.subplots(2, 5, figsize=(FIG_W2, 3.3))
for ax, (k, lab, prior, xl), letter in zip(axs.flat, spec, "abcdefghij"):
    x = np.linspace(*xl, 400)
    ax.fill_between(x, prior.pdf(x) / prior.pdf(x).max(), color="#d6d5cf", lw=0, label="Prior")
    for post, col, name in [(pf, CAT[0], "Year 1 fit"), (pr, CAT[1], "Year 2 fit")]:
        kde = stats.gaussian_kde(post[k])
        xx = np.linspace(post[k].min(), post[k].max(), 300)
        d = kde(xx)
        ax.plot(xx, d / d.max(), color=col, lw=1.3, label=name)
    ax.set_xlim(*xl)
    if xl == (0, 1):
        ax.set_xticks([0, 0.5, 1])
    if k == "f_dew":
        ax.annotate(f"posterior mean\n{pf[k].mean():.3f} (Year 1)\n{pr[k].mean():.3f} (Year 2)", (0.0, 0.9), xytext=(0.25, 0.75),
                    fontsize=7, color=INK2, arrowprops={"arrowstyle": "->", "lw": 0.6, "color": INK2})
    ax.set_yticks([])
    ax.spines["left"].set_visible(False)
    ax.set_xlabel(lab, fontsize=7)
    panel(ax, letter)
hh, ll = axs[0, 0].get_legend_handles_labels()
fig.tight_layout(h_pad=1.2, w_pad=0.6, rect=(0, 0.06, 1, 1))
fig.legend(hh, ll, loc="lower center", ncol=3, fontsize=7)
save(fig, "Fig4_posteriors")

# ---------------- Fig. 6: example nights ----------------
hr = pd.read_pickle(os.path.join(WORK, "hourly.pkl"))
r5 = pd.read_pickle(os.path.join(WORK, "retrieval5_fwd.pkl"))
st = pd.read_pickle(os.path.join(WORK, "station_5min_proc.pkl"))
ev = pd.read_pickle(os.path.join(WORK, "hourly_eval_fwd.pkl"))
ev = ev[ev["sel"]]
night_id = (ev.index + pd.Timedelta(hours=7) - pd.Timedelta(hours=12)).normalize()
g = ev.groupby(night_id).agg(n=("ref", "size"), tcc=("tcc", "mean"), w=("tcwv", "mean"), reg=("regime", "first"))
g = g[g["n"] >= 9]
picks = [g[(g["tcc"] < 0.15)].sort_values("w").index[len(g[g["tcc"] < 0.15]) // 3],
         g[(g["tcc"].between(0.35, 0.65))].sort_values("n").index[-1],
         g[(g["tcc"] > 0.85) & (g["w"] > 5)].sort_values("n").index[-1]]
titles = ["Clear, dry", "Partly cloudy", "Overcast, humid"]
fig, axs = plt.subplots(2, 3, figsize=(FIG_W2, 3.6), sharex="col", gridspec_kw={"height_ratios": [1.5, 1]})
for j, (nd, ttl) in enumerate(zip(picks, titles)):
    t0 = nd + pd.Timedelta(hours=12) - pd.Timedelta(hours=7)
    t1 = t0 + pd.Timedelta(hours=24)
    r = r5.loc[t0:t1]
    e = ev.loc[t0:t1]
    s = st.loc[r.index]
    tl = lambda ix: (ix + pd.Timedelta(hours=7))
    ax = axs[0, j]
    ax.fill_between(tl(r.index), r["eps_mean"] - 1.645 * r["eps_sd_tot"], r["eps_mean"] + 1.645 * r["eps_sd_tot"],
                    color=CAT[0], alpha=0.18, lw=0)
    ax.plot(tl(r.index), r["eps_mean"], color=CAT[0], lw=1.2, label=r"Retrieved $\hat\varepsilon^{*}_{sky}$ (90% band)")
    ax.plot(tl(r.index), r["eps_model"], color=CAT[2], lw=1.2, label="Proposed law, Eqs. (6)–(8)")
    ax.step(tl(e.index - pd.Timedelta(minutes=30)), e["ref"], where="mid", color=CAT[1], lw=1.2, label="ERA5 reference")
    ax.set_title(f"{ttl}: {(nd + pd.Timedelta(hours=12)).strftime('%d %b %Y')}\n"
                 f"tcc = {g.loc[nd, 'tcc']:.2f}, tcwv = {g.loc[nd, 'w']:.1f} cm", fontsize=7)
    ax.set_ylim(0.65, 1.05)
    ax.grid(axis="y")
    panel(ax, "abc"[j])
    ax2 = axs[1, j]
    ax2.plot(tl(s.index), s["Ta"], color=CAT[1], lw=1.0, label="$T_a$")
    ax2.plot(tl(s.index), s["Tm"], color=CAT[0], lw=1.0, label="$T_m$")
    ax2.plot(tl(s.index), s["Td"], color=CAT[2], lw=1.0, label="$T_d$")
    ax2.grid(axis="y")
    ax2.xaxis.set_major_locator(plt.matplotlib.dates.HourLocator(byhour=range(0, 24, 3)))
    ax2.xaxis.set_major_formatter(plt.matplotlib.dates.DateFormatter("%H:%M"))
    ax2.set_xlabel("Local time")
    panel(ax2, "def"[j])
axs[0, 0].set_ylabel(r"Sky emissivity (–)")
axs[1, 0].set_ylabel("Temperature (°C)")
h1, l1 = axs[0, 0].get_legend_handles_labels()
h2, l2 = axs[1, 0].get_legend_handles_labels()
fig.tight_layout(h_pad=0.6, w_pad=0.8, rect=(0, 0.07, 1, 1))
fig.legend(h1, l1, loc="lower center", ncol=3, fontsize=7)
axs[1, 0].legend(fontsize=7, ncol=3, loc="upper right")
save(fig, "Fig5_example_nights")

# ---------------- Fig. 7: validation ----------------
vf = pd.read_csv(os.path.join(WORK, "validation_fwd.csv"), index_col=0)
vr = pd.read_csv(os.path.join(WORK, "validation_rev.csv"), index_col=0)
fig = plt.figure(figsize=(FIG_W2, 4.6))
gs = fig.add_gridspec(2, 3, height_ratios=[1, 0.95], hspace=0.55, wspace=0.42)
for j, (col, name) in enumerate([("ret", r"Retrieved $\hat\varepsilon^{*}_{sky}$"), ("law", "Proposed law, Eqs. (6)–(8)"),
                                 ("best", "Best benchmark (" + json.load(open(os.path.join(WORK, "stats_validation_fwd.json")))["best_benchmark"].split(" (")[0] + " + CD)")]):
    ax = fig.add_subplot(gs[0, j])
    hb = ax.hexbin(ev["ref"], ev[col], gridsize=40, extent=(0.65, 1.05, 0.65, 1.05), mincnt=1, cmap="Blues", lw=0)
    ax.plot([0.65, 1.05], [0.65, 1.05], color=MUTED, lw=0.7)
    d = ev[col] - ev["ref"]
    ax.text(0.04, 0.96, f"MBE = {d.mean():+.3f}\nRMSE = {np.sqrt((d ** 2).mean()):.3f}\nr = {np.corrcoef(ev['ref'], ev[col])[0, 1]:.2f}",
            transform=ax.transAxes, va="top", fontsize=7)
    ax.set_xlabel(r"ERA5 $\varepsilon_{sky}$ (–)")
    ax.set_ylabel(name, fontsize=7)
    ax.set_aspect("equal")
    panel(ax, "abc"[j])
ax = fig.add_subplot(gs[1, :2])
order = ["Retrieval (this study)", "Proposed law, Eqs. (5)-(6)", "Brunt (1932)", "Swinbank (1963)", "Idso and Jackson (1969)",
         "Brutsaert (1975)", "Prata (1996)", "Dilley and O'Brien (1998)"]
labels = ["Retrieval", "Proposed law", "Brunt", "Swinbank", "Idso–Jackson", "Brutsaert", "Prata", "Dilley–O'Brien"]
x = np.arange(len(order))
ax.bar(x - 0.19, vf.loc[order, "RMSE"], 0.36, color=CAT[0], label="Test on Year 2 (fit Year 1)")
ax.bar(x + 0.19, vr.loc[order, "RMSE"], 0.36, color=CAT[1], label="Test on Year 1 (fit Year 2)")
ax.set_xticks(x, labels, rotation=25, ha="right")
ax.set_ylabel("RMSE against ERA5 (–)")
ax.set_ylim(0, 0.085)
ax.legend(fontsize=7, loc="upper center", ncol=2)
ax.grid(axis="y")
panel(ax, "d")
ax = fig.add_subplot(gs[1, 2])
mo = (ev.index + pd.Timedelta(hours=7)).month
for col, c, name in [("ret", CAT[0], "Retrieval"), ("law", CAT[2], "Proposed law"), ("best", CAT[1], "Best benchmark")]:
    m = (ev[col] - ev["ref"]).groupby(mo).mean().reindex(range(1, 13))
    ax.plot(range(1, 13), m, color=c, marker="o", ms=3, label=name)
ax.axhline(0, color=MUTED, lw=0.6)
ax.set_xticks(range(1, 13), list("JFMAMJJASOND"))
ax.set_ylabel("Monthly MBE (–)")
ax.set_ylim(-0.095, 0.075)
ax.legend(fontsize=7, loc="lower right", ncol=1, borderaxespad=0.2)
ax.grid(axis="y")
panel(ax, "e")
save(fig, "Fig6_validation")

# ---------------- Fig. 8: clear-sky law ----------------
H = hr.loc[ev.index]
clr = H["tcc"] < 0.1
Hc = H[clr]
TaK = Hc["Ta"].values + 273.15
refc = Hc["strdc"].values / (SIGMA * TaK ** 4)
w = Hc["tcwv"].values
e = esat(Hc["Td"].values)
wp = 46.5 * e / TaK
fig, axs = plt.subplots(1, 2, figsize=(FIG_W2, 2.7))
ax = axs[0]
ax.scatter(w, refc, s=4, color=MUTED, alpha=0.4, lw=0, label="ERA5 clear-sky (strdc), tcc < 0.1")
ww = np.linspace(1, 7, 100)
for r in range(4):
    a, b = pf["a_r"][:, r], pf["b_r"][:, r]
    curves = 1 - (1 + ww[None]) * np.exp(-np.sqrt(np.clip(a[:, None] + b[:, None] * ww[None], 1e-6, None)))
    ax.plot(ww, curves.mean(0), color=CAT[r], lw=1.4, label=REGIME_NAMES[r])
ax.plot(ww, 1 - (1 + ww) * np.exp(-np.sqrt(1.2 + 3 * ww)), color="#0b0b0b", lw=1.0, ls="--", label="Prata (1996), original")
ax.set_xlabel("Precipitable water, tcwv (cm)")
ax.set_ylabel(r"Clear-sky emissivity (–)")
ax.set_ylim(0.65, 1.0)
ax.legend(fontsize=7, loc="upper left")
ax.grid()
panel(ax, "a")
ax = axs[1]
reg = Hc["regime"].values.astype(int)
ecl = 1 - (1 + w) * np.exp(-np.sqrt(np.clip(pf["a_r"].mean(0)[reg] + pf["b_r"].mean(0)[reg] * w, 1e-6, None)))
cands = {"Proposed, Eq. (6)": ecl, "Brunt (1932)": 0.52 + 0.065 * np.sqrt(e),
         "Prata (1996)": 1 - (1 + wp) * np.exp(-np.sqrt(1.2 + 3 * wp)),
         "Dilley–O'Brien (1998)": (59.38 + 113.7 * (TaK / 273.16) ** 6 + 96.96 * np.sqrt(465 * e / TaK / 25)) / (SIGMA * TaK ** 4)}
bins = np.arange(1.5, 7.01, 0.75)
for i, (k, v) in enumerate(cands.items()):
    m = pd.Series(v - refc).groupby(pd.cut(w, bins)).mean()
    ax.plot(0.5 * (bins[1:] + bins[:-1]), m.values, color=CAT[i], marker="o", ms=3, label=k)
ax.axhline(0, color=MUTED, lw=0.6)
ax.set_xlabel("Precipitable water, tcwv (cm)")
ax.set_ylabel("Mean bias against strdc (–)")
ax.legend(fontsize=7, loc="upper right")
ax.grid(axis="y")
panel(ax, "b")
fig.tight_layout(w_pad=1.5)
save(fig, "FigS3_clearsky")

# ---------------- Fig. 9: sensitivity ----------------
so = pd.read_csv(os.path.join(WORK, "sobol.csv"))
agg = so.groupby("input")[["S1", "ST"]].agg(["mean", "min", "max"])
names = {"delta_s": r"$\delta_s$", "eps_m": r"$\varepsilon_m$", "rain_thr": "Rain threshold", "tilt": "Tilt",
         "dew_sub": "Dew-point substitution"}
order = ["delta_s", "eps_m", "rain_thr", "tilt", "dew_sub"]
fig, axs = plt.subplots(1, 3, figsize=(FIG_W2, 2.5), gridspec_kw={"width_ratios": [1.4, 1, 1]})
x = np.arange(len(order))
for off, idx, col, lab in [(-0.19, "S1", CAT[0], "First order, $S_1$"), (0.19, "ST", CAT[1], "Total order, $S_T$")]:
    mean = agg.loc[order, (idx, "mean")].values
    lo = mean - agg.loc[order, (idx, "min")].values
    hi = agg.loc[order, (idx, "max")].values - mean
    axs[0].bar(x + off, mean, 0.36, color=col, label=lab, yerr=[lo, hi], error_kw={"elinewidth": 0.6, "capsize": 1.5, "ecolor": INK2})
axs[0].set_xticks(x, [names[o] for o in order], rotation=20, ha="right")
axs[0].set_ylabel("Sobol index (–)")
axs[0].legend(fontsize=7)
axs[0].grid(axis="y")
panel(axs[0], "a")
eta = [0.003, 0.01, 0.03]
tags = ["fwd_eta0.003", "fwd", "fwd_eta0.03"]
rm = [pd.read_csv(os.path.join(WORK, f"validation_{t}.csv"), index_col=0).loc["Retrieval (this study)", "RMSE"] for t in tags]
fw = [pd.read_csv(os.path.join(WORK, f"forward_{t}.csv"), index_col=0).loc["Retrieved eps*", "RMSE_K"] for t in tags]
axs[1].plot(eta, rm, color=CAT[0], marker="o", ms=4)
axs[1].set_xscale("log")
axs[1].set_xlabel(r"Allowed hourly drift of $\delta\varepsilon$ (–)")
axs[1].set_ylabel("RMSE against ERA5 (–)")
axs[1].grid()
panel(axs[1], "b")
axs[2].plot(eta, fw, color=CAT[1], marker="o", ms=4)
axs[2].set_xscale("log")
axs[2].set_xlabel(r"Allowed hourly drift of $\delta\varepsilon$ (–)")
axs[2].set_ylabel("Forward-check RMSE of $T_m$ (K)")
axs[2].grid()
panel(axs[2], "c")
for a in axs[1:]:
    a.axvline(0.01, color=MUTED, lw=0.6, ls=":")
    a.set_xticks(eta, ["0.003", "0.01", "0.03"])
    a.minorticks_off()
fig.tight_layout(w_pad=1.3)
save(fig, "Fig8_sensitivity")
json.dump({"example_nights": [str(p.date()) for p in picks], "n_clear_fig8": int(clr.sum())},
          open(os.path.join(WORK, "stats_fig_results.json"), "w"))
print("ok")









