"""Collect result tables (CSV) and a single summary JSON used by the manuscript."""
import glob
import json
import os

import numpy as np
import pandas as pd

from common import TAB, WORK


def J(name):
    p = os.path.join(WORK, name)
    return json.load(open(p)) if os.path.exists(p) else {}


S = {k[:-5]: J(k) for k in os.listdir(WORK) if k.startswith("stats_") and k.endswith(".json")}

# posterior table (both splits)
pf = pd.read_csv(os.path.join(WORK, "posterior_fwd.csv")).set_index("param")
pr = pd.read_csv(os.path.join(WORK, "posterior_rev.csv")).set_index("param")
S["post_fwd"] = pf.to_dict(orient="index")
S["post_rev"] = pr.to_dict(orient="index")
for t in ["fwd", "rev", "fwd_eta0.003", "fwd_eta0.03"]:
    S[f"val_{t}"] = pd.read_csv(os.path.join(WORK, f"validation_{t}.csv"), index_col=0).to_dict(orient="index")
    S[f"fw_{t}"] = pd.read_csv(os.path.join(WORK, f"forward_{t}.csv"), index_col=0).to_dict(orient="index")
for t in ["fwd", "rev"]:
    S[f"clr_{t}"] = pd.read_csv(os.path.join(WORK, f"clearsky_{t}.csv"), index_col=0).to_dict(orient="index")
    S[f"vreg_{t}"] = pd.read_csv(os.path.join(WORK, f"validation_regime_{t}.csv")).to_dict(orient="records")
so = pd.read_csv(os.path.join(WORK, "sobol.csv"))
S["sobol"] = so.groupby("input")[["S1", "ST"]].agg(["mean", "min", "max"]).round(4).to_dict(orient="index")
S["sobol"] = {k: {f"{a}_{b}": v for (a, b), v in d.items()} for k, d in S["sobol"].items()}
sp = pd.read_csv(os.path.join(WORK, "sobol_output_spread.csv"))
S["sobol_spread_sd_mean"] = float(sp["sd"].mean())
daily = pd.read_pickle(os.path.join(WORK, "regimes_daily.pkl"))
reg = daily.groupby("regime").agg(n=("tcwv", "size"), u850=("u850", "mean"), v850=("v850", "mean"),
                                  tcwv=("tcwv", "mean"), tcc=("tcc", "mean"))
months = daily.groupby(["regime", daily.index.month]).size().unstack(fill_value=0)
reg["peak_months"] = [", ".join(pd.to_datetime(months.loc[r].sort_values(ascending=False).index[:3], format="%m").strftime("%b"))
                      for r in reg.index]
S["regimes"] = reg.round(2).to_dict(orient="index")
S["regime_days_total"] = int(len(daily))
S["regime_span"] = [str(daily.index.min().date()), str(daily.index.max().date())]
shards = sorted(glob.glob(os.path.join(WORK, "recovery_*_*.csv")))
if shards:
    rc = pd.concat([pd.read_csv(p) for p in shards], ignore_index=True).drop_duplicates("rep")
    rc.to_csv(os.path.join(TAB, "recovery_all.csv"), index=False)
    S["recovery_cov"] = rc[[c for c in rc.columns if c.endswith("_in90")]].mean().round(3).to_dict()
    S["recovery_err"] = rc[[c for c in rc.columns if c.endswith("_err")]].median().round(4).to_dict()
    S["recovery_n"] = int(len(rc))
hr = pd.read_pickle(os.path.join(WORK, "hourly.pkl"))
u = hr[hr["use"]]
S["n_use_hours"] = int(len(u))
S["station_missing"] = 632
json.dump(S, open(os.path.join(TAB, "summary.json"), "w"), indent=1, default=float)
print("keys:", sorted(S))
