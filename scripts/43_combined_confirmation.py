"""Combined clock and sky-view-factor confirmation of H1, H2 and H5 (review of 2026-12-22, item 5.5).

Scripts 41 and 42 changed one correction at a time. Here both corrections derived with the irradiance channels exchanged are
applied together: the hourly series of the -5 min clock sandbox (script 42) and F_s from the 16.5 deg sensor plane (TILT_DEG).
In a separate folder (sandbox_clock-5_fs/; the adopted files are not touched) the Year 1 fit (05), the profiled parameter
sample (36) and script 40 in subset mode are rerun: delta 0.001 and 0.01 K, 25% and 100% of the nights (five draws), and the
posterior-mean centre with sensor offset 0.025/0.05 K x convection 5/10%. The same subset is run on the adopted files, so both
columns use the same search settings. Hold-out hours, references and the posterior-median cooling potential used to normalise the
design area are the adopted ones (the half-range does not depend on that normalisation).
Output: work/combined_confirmation.csv."""
import json
import os
import shutil
import subprocess
import sys

import pandas as pd

from common import DATA, ROOT, STATION, WORK

here = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(ROOT, "sandbox_clock-5", "work")
SB = os.path.join(ROOT, "sandbox_clock-5_fs")
SW = os.path.join(SB, "work")
TILT = "16.5"
assert os.path.exists(os.path.join(SRC, "hourly.pkl")), "run 42_clock_sensitivity.py first"
os.makedirs(SW, exist_ok=True)
for f in os.listdir(SRC):                                  # hourly series etc. of the -5 min clock rebuild
    if os.path.isfile(os.path.join(SRC, f)) and not f.startswith(("posterior", "stats_fit", "postcorr")):
        if not os.path.exists(os.path.join(SW, f)):
            shutil.copy2(os.path.join(SRC, f), os.path.join(SW, f))
for f in ("hourly_eval_fwd.pkl", "cooling_design.csv"):     # adopted hold-out selection and normalisation
    shutil.copy2(os.path.join(WORK, f), os.path.join(SW, f))
for d in ("merra2", "power"):                              # references, read only: directory junctions
    if not os.path.exists(os.path.join(SW, d)):
        subprocess.run(["cmd", "/c", "mklink", "/J", os.path.join(SW, d), os.path.join(WORK, d)], check=True,
                       stdout=subprocess.DEVNULL)

base = {**os.environ, "M1_DATA": DATA, "M1_STATION": STATION, "PYTHONIOENCODING": "utf-8"}
sb = {**base, "M1_ROOT": SB, "M1_CLOCK_MIN": "-5", "TILT_DEG": TILT}
run = lambda env, *cmd: subprocess.run([sys.executable, os.path.join(here, cmd[0]), *cmd[1:]], env=env, cwd=here, check=True)
if not os.path.exists(os.path.join(SW, "posterior_fwd.npz")):
    run(sb, "05_fit_bayes.py", "fwd")
if not os.path.exists(os.path.join(SW, "profile_summary.json")):
    run({**sb, "NSOB": "4000"}, "36_profile_set.py")
sub = {"IDLIM_SUBSET": "1", "NREP": "5"}
if not os.path.exists(os.path.join(SW, "idlim_summary_combined.json")):
    run({**sb, **sub, "IDLIM_TAG": "_combined"}, "40_identifiability_limits.py")
if not os.path.exists(os.path.join(WORK, "idlim_summary_subset.json")):
    run({**base, **sub, "IDLIM_TAG": "_subset"}, "40_identifiability_limits.py")


def collect(w, tag):
    T = pd.read_csv(os.path.join(w, f"idlim_tolerance{tag}.csv"))
    V = pd.read_csv(os.path.join(w, f"idlim_datavolume{tag}.csv"))
    G = pd.read_csv(os.path.join(w, f"idlim_grid{tag}.csv"))
    S = json.load(open(os.path.join(w, f"idlim_summary{tag}.json")))
    out = {}
    for _, r in T.iterrows():
        out[f"H1 width, delta {r['delta_K']:g} K, {r['direction'].replace('->', ' to ')}"] = r["W_eps"]
    for s in ("random", "stratified"):
        out[f"H2 likelihood-width ratio 100%/25%, {s}"] = S["H2"][s]["ratio_lik"]
        out[f"H2 tolerance-width ratio 100%/25%, {s}"] = S["H2"][s]["ratio_tol0.05"]
    for _, r in G.iterrows():
        lab = ("none" if pd.isna(r["ds_acc_K"]) else f"±{r['ds_acc_K']:g} K") + ", " + \
              ("none" if pd.isna(r["hc_acc"]) else f"±{100 * r['hc_acc']:.0f}%")
        out[f"H5 area half-range, {lab}"] = r["area_half_range_rel"]
        out[f"H5 largest area deviation, {lab}"] = r["max_dev_from_median_design"]
    out["H1 supported"], out["H2 supported"], out["H5 supported"] = (float(S[h]["supported"]) for h in ("H1", "H2", "H5"))
    return out


# files compared: idlim_tolerance_subset.csv, idlim_datavolume_subset.csv, idlim_grid_subset.csv, idlim_summary_subset.json (adopted)
# and idlim_tolerance_combined.csv, idlim_datavolume_combined.csv, idlim_grid_combined.csv, idlim_summary_combined.json (corrected)
for n in ("tolerance", "datavolume", "datavolume_runs", "grid"):          # keep the sandbox results beside the adopted ones,
    shutil.copy2(os.path.join(SW, f"idlim_{n}_combined.csv"), WORK)      # so that 34_verify_results.py can recompute Table S35
for n in ("summary", "sets"):
    shutil.copy2(os.path.join(SW, f"idlim_{n}_combined.json"), WORK)
a, b = collect(WORK, "_subset"), collect(SW, "_combined")
fit = json.load(open(os.path.join(SW, "stats_fit_fwd.json")))
R = pd.DataFrame({"quantity": list(a), "adopted": list(a.values()), "clock -5 min and F_s 16.5 deg": [b.get(k) for k in a]})
R["difference"] = R.iloc[:, 2] - R.iloc[:, 1]
R.to_csv(os.path.join(WORK, "combined_confirmation.csv"), index=False)
print(R.round(4).to_string(), "\nsandbox fit:", fit)
