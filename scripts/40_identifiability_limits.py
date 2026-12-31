"""Identifiability limits from the existing data (sixth revision): three analyses with hypotheses fixed before running.

H1  Temperature accuracy does not identify the absolute emissivity level: among module-parameter vectors whose Year 1 profile
    RMSE lies within delta = 0.01 K of the minimum, the hold-out mean law emissivity spans more than tau = 0.02.
    Tested for delta = 0.001-0.05 K, Year 1 -> Year 2 and Year 2 -> Year 1 (training and evaluation periods exchanged).
H2  More data of the same kind does not remove the radiative-convective ambiguity: using 100% instead of 25% of the Year 1
    nights narrows the range of the hold-out mean emissivity over the likelihood set by less than half (W100 / W25 > 0.5),
    and the range of the tolerance set (+0.05 K) by less than a fifth (ratio > 0.8). Nights are drawn as whole blocks
    (10, 25, 50, 75 and 100%, ten draws each), either at random or stratified by cloud, wind and water vapour; all draws
    are scored on the same hold-out hours.
H5  A design-area uncertainty within +/-10% needs both the sensor offset to +/-0.05 K or better and the convective
    coefficient to +/-10% or better; neither constraint alone reaches it. Tested on a 6 x 6 grid of accuracies
    (offset +/-0.025-0.3 K, convection +/-5-40%) centred on the posterior means and on the two ends of the likelihood set.

Definitions follow scripts 36 and 37: admissible box Phi_A with h_c(1 m/s) in 10-40 W m-2 K-1; profile fit of the law
coefficients on the training hours (Eq. (9) residual); hold-out mean law emissivity; cooling potential of Eq. (13); design area
relative to the posterior-median design, A = Q50 / Q. Bounds are searched by multi-start SLSQP; end points found in one case are
re-used in every case whose feasible region contains them, so nested cases give nested ranges.
Revision (review of 2026-12-22): (i) bounds are searched separately for the hold-out mean emissivity AND for the mean cooling
potential, and design areas come from the direct cooling-potential extremes (the emissivity extremes are kept for comparison);
(ii) in the data-volume runs the tolerance set is searched by its own constrained optimisation, and only candidates that satisfy
its threshold are used (before, the likelihood-set ends were merged in even when they exceeded the tolerance); (iii) the
convection constraint of H5 bounds a_h and b_h each to the stated relative accuracy around the centre with n_h fixed.
Subset mode for confirmation runs (IDLIM_SUBSET=1, outputs tagged with IDLIM_TAG): delta 0.001 and 0.01 K, 25% and 100% of the
nights, posterior-mean centre with offset 0.025/0.05 K x convection 5/10%; the hypothesis file is not written.
Outputs: work/round6_hypotheses.json (written before any result), idlim_tolerance.csv, idlim_datavolume_runs.csv,
idlim_datavolume.csv, idlim_grid.csv, idlim_sets.json, idlim_summary.json."""
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
from scipy.optimize import least_squares, minimize
from scipy.stats import chi2, qmc

import idset_core as C
from common import SIGMA, WORK

keys, lo, hi = C.keys, C.lo, C.hi
NW = int(os.environ.get("NW", max(1, (os.cpu_count() or 2) - 2)))
DELTAS = [0.001, 0.0024, 0.005, 0.0077, 0.01, 0.025, 0.05]
FRACS = [0.10, 0.25, 0.50, 0.75, 1.00]
NREP = int(os.environ.get("NREP", 10))
DS_ACC = [0.025, 0.05, 0.10, 0.15, 0.20, 0.30]
HC_ACC = [0.05, 0.10, 0.15, 0.20, 0.30, 0.40]
TAU = 0.02
SUBSET = os.environ.get("IDLIM_SUBSET", "0") == "1"
TAG = os.environ.get("IDLIM_TAG", "")
if SUBSET:
    DELTAS, FRACS, DS_ACC, HC_ACC = [0.001, 0.01], [0.25, 1.00], [0.025, 0.05], [0.05, 0.10]
    NREP = int(os.environ.get("NREP", 5))
OBJ_SCALE = {"mean": 1.0, "q": 0.01}
HYP = {
    "written": time.strftime("%Y-%m-%d %H:%M:%S"),
    "H1": "Within delta = 0.01 K of the minimum Year 1 profile RMSE, the hold-out mean law emissivity spans more than 0.02 "
          "(both directions).",
    "H2": "W(100%) / W(25%) > 0.5 for the likelihood set and > 0.8 for the tolerance set (+0.05 K), median over draws, "
          "random and stratified night blocks.",
    "H5": "Design-area half-range within 10% needs sensor offset <= +/-0.05 K AND convection <= +/-10%; neither alone "
          "reaches it (posterior-mean centre; the two other centres reported as a check).",
}


# ------------------------------------------------------------------ shared helpers (run in workers too)
def sub(D, idx):
    return {k: v[idx] for k, v in D.items()}


def prof(th, D):
    ec, w = C.eps_close(th, D)
    r = least_squares(lambda psi: w * (C.law(psi, D) - ec), np.clip(C.psi0, C.PLO + 1e-6, C.PHI - 1e-6),
                      bounds=(C.PLO, C.PHI), method="trf", x_scale="jac", max_nfev=400)
    return float(np.sum(r.fun ** 2)), r.x


def lag1_on(D, night):
    ec0, w0 = C.eps_close(C.th_post, D)
    r0 = w0 * (C.law(C.psi0, D) - ec0)
    same = np.r_[False, night[1:] == night[:-1]]
    return float(np.corrcoef(r0[1:][same[1:]], r0[:-1][same[1:]])[0, 1])


class Search:
    """Profile SSR on a training set, law mean and cooling potential on an evaluation set, bounds by multi-start SLSQP."""

    def __init__(self, Dt, De, Le):
        self.Dt, self.De, self.Le, self.cache = Dt, De, Le, {}

    def at(self, th):
        key = tuple(np.round(th, 7))
        if key not in self.cache:
            s, psi = prof(np.asarray(th, float), self.Dt)
            e = C.law(psi, self.De)
            self.cache[key] = {"theta": np.asarray(th, float), "ssr": s, "psi": psi, "mean": float(e.mean()),
                               "q": float(np.nanmean(self.Le * (1 - e)))}
        return self.cache[key]

    def minimum(self, starts, box=(lo, hi), hc=(10.0, 40.0)):
        l, h = box
        w = np.where(h > l, h - l, 1.0)
        to = lambda u: l + np.clip(u, 0, 1) * (h - l)
        cons = [{"type": "ineq", "fun": lambda u: to(u)[1] + to(u)[2] - hc[0]},
                {"type": "ineq", "fun": lambda u: hc[1] - to(u)[1] - to(u)[2]}]
        best = min((self.at(t) for t in starts), key=lambda c: c["ssr"])
        for t in starts:
            r = minimize(lambda u: self.at(to(u))["ssr"], (np.clip(t, l, h) - l) / w, method="SLSQP", bounds=[(0, 1)] * len(keys),
                         constraints=cons, options={"eps": 1e-3, "maxiter": 80, "ftol": 1e-9})
            c = self.at(to(r.x))
            if c["ssr"] < best["ssr"] and hc[0] - 1e-9 <= c["theta"][1] + c["theta"][2] <= hc[1] + 1e-9:
                best = c
        return best

    def bounds(self, thr, starts, box=(lo, hi), hc=(10.0, 40.0), k=3, objs=("mean", "q")):
        """End points of the evaluation mean emissivity and of the mean cooling potential over {theta in box, hc range:
        SSR <= thr}, each searched by its own SLSQP runs; returns all feasible end candidates."""
        l, h = box
        w = np.where(h > l, h - l, 1.0)
        to = lambda u: l + np.clip(u, 0, 1) * (h - l)
        ok = lambda c: (np.all(c["theta"] >= l - 1e-9) and np.all(c["theta"] <= h + 1e-9)
                        and hc[0] - 1e-9 <= c["theta"][1] + c["theta"][2] <= hc[1] + 1e-9 and c["ssr"] <= thr * (1 + 1e-6))
        C0 = [self.at(np.clip(t, l, h)) for t in starts]
        C0 = [c for c in C0 if hc[0] <= c["theta"][1] + c["theta"][2] <= hc[1]]
        feas = [c for c in C0 if ok(c)]
        cons = [{"type": "ineq", "fun": lambda u: (thr - self.at(to(u))["ssr"]) / C.sig_y ** 2},
                {"type": "ineq", "fun": lambda u: to(u)[1] + to(u)[2] - hc[0]},
                {"type": "ineq", "fun": lambda u: hc[1] - to(u)[1] - to(u)[2]}]
        out = list(feas)
        for obj in objs:
            fs = sorted(feas, key=lambda c: c[obj])
            st = {"lo": fs[:k], "hi": fs[::-1][:k]} if fs else {"lo": sorted(C0, key=lambda c: c["ssr"])[:k],
                                                               "hi": sorted(C0, key=lambda c: c["ssr"])[:k]}
            for sgn, nm in ((1, "lo"), (-1, "hi")):
                for c in st[nm]:
                    r = minimize(lambda u: sgn * OBJ_SCALE[obj] * self.at(to(u))[obj], (c["theta"] - l) / w, method="SLSQP",
                                 bounds=[(0, 1)] * len(keys), constraints=cons,
                                 options={"eps": 1e-3, "maxiter": 60, "ftol": 1e-7})
                    cc = self.at(to(r.x))
                    if ok(cc):
                        out.append(cc)
        return out


def ends(cands, thr, box=(lo, hi), hc=(10.0, 40.0), key="mean"):
    """Feasible candidates with the smallest and the largest value of key ('mean' emissivity or cooling potential 'q')."""
    l, h = box
    f = [c for c in cands if np.all(c["theta"] >= l - 1e-9) and np.all(c["theta"] <= h + 1e-9)
         and hc[0] - 1e-9 <= c["theta"][1] + c["theta"][2] <= hc[1] + 1e-9 and c["ssr"] <= thr * (1 + 1e-6)]
    if not f:
        return None, None
    return min(f, key=lambda c: c[key]), max(f, key=lambda c: c[key])


def slim(c):
    return {"theta": c["theta"].tolist(), "ssr": c["ssr"], "psi": c["psi"].tolist(), "mean": c["mean"], "q": c["q"]}


def fat(c):
    return {"theta": np.array(c["theta"]), "ssr": c["ssr"], "psi": np.array(c["psi"]), "mean": c["mean"], "q": c["q"]}


# ------------------------------------------------------------------ worker state
G = {}


def init(D2, L2, TH):
    G.update(D2=D2, L2=L2, TH=TH, D1=C.D1, L1=SIGMA * (C.D1["Ta"] + 273.15) ** 4)


def task_tolerance(direction, thr, starts):
    Dt, De, Le = (G["D1"], G["D2"], G["L2"]) if direction == "Y1->Y2" else (G["D2"], G["D1"], G["L1"])
    S = Search(Dt, De, Le)
    return [slim(c) for c in S.bounds(thr, [np.array(s) for s in starts])]


def task_profiles(direction, chunk):
    Dt = G["D1"] if direction == "Y1->Y2" else G["D2"]
    De, Le = (G["D2"], G["L2"]) if direction == "Y1->Y2" else (G["D1"], G["L1"])
    out = []
    for t in G["TH"][chunk[0]:chunk[1]]:
        s, psi = prof(t, Dt)
        e = C.law(psi, De)
        out.append((s, float(e.mean()), float(np.nanmean(Le * (1 - e)))))
    return out


def task_volume(scheme, frac, rep, idx, night):
    D2, L2, TH = G["D2"], G["L2"], G["TH"]
    Dt = sub(G["D1"], idx)
    n = len(idx)
    S = Search(Dt, D2, L2)
    res = [S.at(t) for t in TH]
    ssr = np.array([c["ssr"] for c in res])
    best = S.minimum([res[i]["theta"] for i in np.argsort(ssr)[:3]])
    rho = lag1_on(Dt, night)
    neff = (1 - rho) / (1 + rho)
    dlik = C.sig_y ** 2 * chi2.ppf(0.95, 7) / neff
    thr_lik = best["ssr"] + dlik
    rmin = np.sqrt(best["ssr"] / n)
    thr_tol = {d: n * (rmin + d) ** 2 for d in (0.01, 0.05)}
    order = np.argsort(ssr)
    cand_lik = S.bounds(thr_lik, [best["theta"]] + [res[i]["theta"] for i in order[:40]], k=3)
    allc = cand_lik + [best] + list(res)
    lo_l, hi_l = ends(allc, thr_lik)
    qlo_l, qhi_l = ends(allc, thr_lik, key="q")
    row = {"scheme": scheme, "fraction": frac, "rep": rep, "n_hours": n, "n_nights": int(len(np.unique(night))),
           "rmse_min_K": rmin, "lag1": rho, "delta_ssr_lik": dlik, "lik_rmse_rise_K": np.sqrt(thr_lik / n) - rmin,
           "lik_mean_lo": lo_l["mean"], "lik_mean_hi": hi_l["mean"], "lik_q_lo": qlo_l["q"], "lik_q_hi": qhi_l["q"],
           "n_lik_sampled": int(np.sum(ssr <= thr_lik))}
    for d, thr in thr_tol.items():
        # own constrained search: starts are the feasible members (sampled, likelihood-set candidates, best); every
        # candidate used must satisfy this tolerance threshold (ends() checks it)
        st = [best["theta"]] + [c["theta"] for c in allc if c["ssr"] <= thr * (1 + 1e-6)]
        cand = S.bounds(thr, st, k=2)
        a, b = ends(cand + allc, thr)
        qa, qb = ends(cand + allc, thr, key="q")
        row[f"tol{d}_n"] = int(np.sum(ssr <= thr))
        row[f"tol{d}_mean_lo"], row[f"tol{d}_mean_hi"] = a["mean"], b["mean"]
        row[f"tol{d}_q_lo"], row[f"tol{d}_q_hi"] = qa["q"], qb["q"]
    # hold-out temperature RMSE (Eq. (9) residual) of the best member
    ec2, w2 = C.eps_close(best["theta"], D2)
    row["holdout_rmse_K"] = float(np.sqrt(np.nanmean((w2 * (C.law(best["psi"], D2) - ec2)) ** 2)))
    row["best_mean"] = best["mean"]
    return row


def task_grid(cell, box, hcr, starts):
    S = Search(G["D1"], G["D2"], G["L2"])
    l, h = np.array(box[0]), np.array(box[1])
    return cell, [slim(c) for c in S.bounds(cell["thr"], [np.array(s) for s in starts], box=(l, h), hc=hcr, k=3)]


def task_lawfree(cell, box, hcr):
    l, h = np.array(box[0]), np.array(box[1])
    corners = np.array(np.meshgrid(*[[0, 1]] * len(keys))).reshape(len(keys), -1).T
    U = np.r_[corners, qmc.Sobol(len(keys), scramble=True, seed=35).random(1024)]
    T = l + U * (h - l)
    hc = T[:, 1] + T[:, 2]
    T = T[(hc >= hcr[0]) & (hc <= hcr[1])]
    E = np.array([C.eps_close(t, G["D2"])[0] for t in T])
    half = (E.max(0) - E.min(0)) / 2
    return cell["id"], {"lf_half_median": float(np.median(half)), "lf_frac_within_tau": float(np.mean(half <= TAU))}


# ------------------------------------------------------------------ main
def main():
    t00 = time.time()
    log = lambda *a: print(f"[{time.time() - t00:7.0f} s]", *a, flush=True)
    hp = os.path.join(WORK, "round6_hypotheses.json")
    if not os.path.exists(hp) and not SUBSET:           # written once, before any result of this script exists
        json.dump(HYP, open(hp, "w"), indent=1)
    ev, H2, D2, L2, REF = C.holdout()
    PT = pd.read_csv(os.path.join(WORK, "profile_theta.csv"))
    TH = PT[keys].values
    PS = json.load(open(os.path.join(WORK, "profile_summary.json")))
    CD = pd.read_csv(os.path.join(WORK, "cooling_design.csv")).set_index("source")["q_mean"]
    Q50 = float(CD["law, posterior P50"])
    n1, n2 = C.n1, len(ev)
    L1 = SIGMA * (C.D1["Ta"] + 273.15) ** 4
    summ = {"hypotheses": HYP, "n_Y1": n1, "n_holdout": n2, "Q50": Q50}
    pool = ProcessPoolExecutor(NW, initializer=init, initargs=(D2, L2, TH))
    init(D2, L2, TH)

    # ============================================================== H1: tolerance curve, both directions
    log("H1: profiles of the sampled theta on the hold-out hours (reverse direction)")
    ch = [(i, min(i + 200, len(TH))) for i in range(0, len(TH), 200)]
    rev = [r for part in pool.map(task_profiles, ["Y2->Y1"] * len(ch), ch) for r in part]
    SS = {"Y1->Y2": (n1 * PT["profile_rmse_K"].values ** 2, PT["law_mean_Y2"].values, PT["q_cool_law"].values),
          "Y2->Y1": tuple(np.array(v) for v in zip(*rev))}
    tol_rows, MINS, TC = [], {}, {}
    for direction, (ssr, mean, qq) in SS.items():
        Dt, De, Le, n = (C.D1, D2, L2, n1) if direction == "Y1->Y2" else (D2, C.D1, L1, n2)
        S = Search(Dt, De, Le)
        best = S.minimum([TH[i] for i in np.argsort(ssr)[:5]])
        MINS[direction] = best
        rmin = np.sqrt(best["ssr"] / n)
        log(direction, f"sampled minimum RMSE {np.sqrt(ssr.min() / n):.5f} K, refined {rmin:.5f} K")
        order = np.argsort(ssr)
        jobs = []
        for d in DELTAS:
            thr = n * (rmin + d) ** 2
            m = np.where(ssr <= thr)[0]
            st = [best["theta"]] + [TH[i] for i in (m[np.argsort(mean[m])] if len(m) else order[:6])]
            st = st[:1] + st[1:4] + st[-3:] if len(st) > 7 else st
            jobs.append((d, thr, pool.submit(task_tolerance, direction, thr, [s.tolist() for s in st])))
        cands = [best]
        for d, thr, f in jobs:
            cands += [fat(c) for c in f.result()]
        TC[direction] = cands
        for d, thr, _ in jobs:
            m = ssr <= thr
            a, b = ends(cands, thr)
            qa, qb = ends(cands, thr, key="q")
            qn = Q50 if direction == "Y1->Y2" else best["q"]
            tol_rows.append({"direction": direction, "delta_K": d, "rmse_min_K": rmin, "rmse_limit_K": rmin + d,
                             "n_sampled_members": int(m.sum()), "mean_lo": a["mean"], "mean_hi": b["mean"],
                             "W_eps": b["mean"] - a["mean"], "q_lo": qa["q"], "q_hi": qb["q"], "q_nominal": qn,
                             "area_lo": qn / qb["q"], "area_hi": qn / qa["q"],
                             "q_at_mean_lo": a["q"], "q_at_mean_hi": b["q"],
                             "sampled_mean_lo": float(mean[m].min()) if m.any() else np.nan,
                             "sampled_mean_hi": float(mean[m].max()) if m.any() else np.nan,
                             "theta_lo": dict(zip(keys, np.round(a["theta"], 4).tolist())),
                             "theta_hi": dict(zip(keys, np.round(b["theta"], 4).tolist()))})
    TOL = pd.DataFrame(tol_rows)
    for dr in TOL["direction"].unique():                       # nested thresholds must give nested ranges
        g = TOL[TOL["direction"] == dr]
        for c in ("W_eps", "area_hi"):
            assert np.all(np.diff(g[c].values) >= -1e-9), (dr, c, g[c].values)
        assert np.all(np.diff(g["area_lo"].values) <= 1e-9), (dr, g["area_lo"].values)
    TOL.to_csv(os.path.join(WORK, f"idlim_tolerance{TAG}.csv"), index=False)
    log(TOL[["direction", "delta_K", "n_sampled_members", "mean_lo", "mean_hi", "W_eps", "area_lo", "area_hi"]].round(4).to_string())
    h1 = TOL[np.isclose(TOL["delta_K"], 0.01)]
    summ["H1"] = {"W_eps_at_0.01K": dict(zip(h1["direction"], h1["W_eps"].round(4))),
                  "supported": bool((h1["W_eps"] > TAU).all())}

    # ============================================================== H2: data volume
    log("H2: data volume")
    night = C.night1
    codes, uniq = pd.factorize(night)
    nN = len(uniq)
    feat = pd.DataFrame({"n": codes, "tcc": C.D1["tcc"], "v": C.D1["v"], "w": C.D1["tcwv"]}).groupby("n").mean()
    strat = (pd.qcut(feat["tcc"].rank(method="first"), 3, labels=False).astype(int) * 6
             + pd.qcut(feat["v"].rank(method="first"), 3, labels=False).astype(int) * 2
             + pd.qcut(feat["w"].rank(method="first"), 2, labels=False).astype(int)).values
    jobs = []
    for scheme in ("random", "stratified"):
        for frac in FRACS:
            for rep in range(1 if frac == 1.0 else NREP):
                if frac == 1.0 and scheme == "stratified":
                    continue
                rng = np.random.default_rng([40, int(frac * 100), rep, int(scheme == "stratified")])
                k = int(round(frac * nN))
                if frac == 1.0:
                    pick = np.arange(nN)
                elif scheme == "random":
                    pick = rng.choice(nN, k, replace=False)
                else:
                    pick = []
                    for s in np.unique(strat):
                        mem = np.where(strat == s)[0]
                        pick += list(rng.choice(mem, max(1, int(round(frac * len(mem)))), replace=False))
                    pick = np.array(pick)
                idx = np.sort(np.where(np.isin(codes, pick))[0])
                jobs.append(pool.submit(task_volume, scheme, frac, rep, idx, codes[idx]))
    VR = pd.DataFrame([j.result() for j in jobs])
    VR["W_lik"] = VR["lik_mean_hi"] - VR["lik_mean_lo"]
    VR["W_tol0.05"] = VR["tol0.05_mean_hi"] - VR["tol0.05_mean_lo"]
    VR["W_tol0.01"] = VR["tol0.01_mean_hi"] - VR["tol0.01_mean_lo"]
    VR["area_range_lik"] = Q50 / VR["lik_q_lo"] - Q50 / VR["lik_q_hi"]
    VR.to_csv(os.path.join(WORK, f"idlim_datavolume_runs{TAG}.csv"), index=False)
    full = VR[VR["fraction"] == 1.0].iloc[0]
    agg = []
    for scheme in ("random", "stratified"):
        for frac in FRACS:
            g = VR[(VR["fraction"] == frac) & ((VR["scheme"] == scheme) | (VR["fraction"] == 1.0))]
            agg.append({"scheme": scheme, "fraction": frac, "draws": len(g), "n_hours_median": float(g["n_hours"].median()),
                        **{f"{c}_{s}": float(f(g[c])) for c in ("rmse_min_K", "holdout_rmse_K", "W_lik", "W_tol0.01", "W_tol0.05",
                                                                "area_range_lik", "lik_rmse_rise_K")
                           for s, f in (("median", np.median), ("p10", lambda x: np.quantile(x, 0.1)),
                                        ("p90", lambda x: np.quantile(x, 0.9)))}})
    VA = pd.DataFrame(agg)
    VA.to_csv(os.path.join(WORK, f"idlim_datavolume{TAG}.csv"), index=False)
    log(VA[["scheme", "fraction", "rmse_min_K_median", "holdout_rmse_K_median", "W_lik_median", "W_tol0.05_median",
            "area_range_lik_median"]].round(4).to_string())
    h2 = {}
    for scheme in ("random", "stratified"):
        w25 = VA[(VA["scheme"] == scheme) & (VA["fraction"] == 0.25)].iloc[0]
        h2[scheme] = {"ratio_lik": float(full["W_lik"] / w25["W_lik_median"]),
                      "ratio_tol0.05": float(full["W_tol0.05"] / w25["W_tol0.05_median"])}
    summ["H2"] = {**h2, "supported": bool(all(v["ratio_lik"] > 0.5 and v["ratio_tol0.05"] > 0.8 for v in h2.values()))}

    # ============================================================== H5: measurement-accuracy grid
    log("H5: accuracy grid")
    thr = n1 * PT["profile_rmse_K"].min() ** 2 + PS["delta_ssr_lik"]
    CENT = {"posterior mean": C.th_post}
    if not SUBSET:
        ob = PS["optimised_bounds"]["likelihood"]
        CENT.update({"likelihood-set low end": np.array([ob["lo"]["theta"][k] for k in keys]),
                     "likelihood-set high end": np.array([ob["hi"]["theta"][k] for k in keys])})
    iS, iA, iB, iN = keys.index("delta_s"), keys.index("a_h"), keys.index("b_h"), keys.index("n_h")
    cells = []
    for cname, c0 in CENT.items():
        for dsa in DS_ACC + [None]:
            for hca in HC_ACC + [None]:
                l, h = lo.copy(), hi.copy()
                if dsa is not None:
                    l[iS], h[iS] = max(lo[iS], c0[iS] - dsa), min(hi[iS], c0[iS] + dsa)
                if hca is not None:
                    for i in (iA, iB):
                        l[i], h[i] = max(lo[i], c0[i] * (1 - hca)), min(hi[i], c0[i] * (1 + hca))
                    l[iN] = h[iN] = c0[iN]
                cells.append({"id": len(cells), "centre": cname, "ds_acc": dsa, "hc_acc": hca, "thr": thr,
                              "lo": l, "hi": h})
    sob = qmc.Sobol(len(keys), scramble=True, seed=40).random(96)
    known = [fat(slim(c)) for c in TC["Y1->Y2"]]          # end points of the tolerance search (training = Year 1)
    jobs = []
    for cell in cells:
        l, h = cell["lo"], cell["hi"]
        st = [CENT[cell["centre"]]] + [l + u * (h - l) for u in sob]
        st += [c["theta"] for c in known if np.all(c["theta"] >= l - 1e-9) and np.all(c["theta"] <= h + 1e-9)][:6]
        jobs.append(pool.submit(task_grid, {"id": cell["id"], "thr": thr}, (l.tolist(), h.tolist()), (10.0, 40.0),
                                [s.tolist() for s in st]))
    lf = {i: v for i, v in pool.map(task_lawfree, cells, [(c["lo"].tolist(), c["hi"].tolist()) for c in cells],
                                    [(10.0, 40.0)] * len(cells))}
    CANDS = list(known)
    for j in jobs:
        CANDS += [fat(c) for c in j.result()[1]]
    # one restart round from points found in other cells that are more extreme within a cell's box
    redo = []
    for cell in cells:
        a, b = ends(CANDS, thr, box=(cell["lo"], cell["hi"]))
        if a is not None:
            redo.append(pool.submit(task_grid, {"id": cell["id"], "thr": thr}, (cell["lo"].tolist(), cell["hi"].tolist()),
                                    (10.0, 40.0), [a["theta"].tolist(), b["theta"].tolist()]))
    for j in redo:
        CANDS += [fat(c) for c in j.result()[1]]
    pool.shutdown()
    grows = []
    for cell in cells:
        a, b = ends(CANDS, thr, box=(cell["lo"], cell["hi"]))
        if a is None:
            continue
        qa, qb = ends(CANDS, thr, box=(cell["lo"], cell["hi"]), key="q")
        alo, ahi = Q50 / qb["q"], Q50 / qa["q"]        # direct cooling-potential extremes: high q -> small area
        grows.append({"centre": cell["centre"], "ds_acc_K": cell["ds_acc"], "hc_acc": cell["hc_acc"],
                      "mean_lo": a["mean"], "mean_hi": b["mean"], "W_eps": b["mean"] - a["mean"],
                      "q_min": qa["q"], "q_max": qb["q"],
                      "area_lo_at_mean_ends": Q50 / a["q"], "area_hi_at_mean_ends": Q50 / b["q"],
                      "area_lo": alo, "area_hi": ahi, "area_range": ahi - alo,
                      "area_half_range_rel": (ahi - alo) / (ahi + alo),
                      "max_dev_from_median_design": max(1 - alo, ahi - 1), **lf[cell["id"]]})
    GR = pd.DataFrame(grows)
    GR.to_csv(os.path.join(WORK, f"idlim_grid{TAG}.csv"), index=False)
    # whole likelihood set (= unconstrained cell) and tolerance set (+0.05 K, Year 1 calibration) with direct cooling-potential
    # extremes, for Table 11 and Fig. 10d
    unc = GR[(GR["centre"] == "posterior mean") & GR["ds_acc_K"].isna() & GR["hc_acc"].isna()].iloc[0]
    sets = {"Q50": Q50, "likelihood": {k: float(unc[k]) for k in ("mean_lo", "mean_hi", "q_min", "q_max", "area_lo", "area_hi",
                                                                   "area_lo_at_mean_ends", "area_hi_at_mean_ends")}}
    t05 = TOL[(TOL["direction"] == "Y1->Y2") & np.isclose(TOL["delta_K"], 0.05)]
    if len(t05):
        r5 = t05.iloc[0]
        sets["tolerance_0.05"] = {"mean_lo": float(r5["mean_lo"]), "mean_hi": float(r5["mean_hi"]), "q_min": float(r5["q_lo"]),
                                  "q_max": float(r5["q_hi"]), "area_lo": float(r5["area_lo"]), "area_hi": float(r5["area_hi"]),
                                  "q_at_mean_ends": [float(r5["q_at_mean_hi"]), float(r5["q_at_mean_lo"])]}
    json.dump(sets, open(os.path.join(WORK, f"idlim_sets{TAG}.json"), "w"), indent=1)
    pm = GR[GR["centre"] == "posterior mean"]
    log(pm.pivot_table(index="ds_acc_K", columns="hc_acc", values="area_half_range_rel", dropna=False).round(3).to_string())
    both = pm[pm["ds_acc_K"].notna() & pm["hc_acc"].notna()]
    alone = pm[pm["ds_acc_K"].isna() ^ pm["hc_acc"].isna()]
    within = both[both["area_half_range_rel"] <= 0.10]
    alone_ok = alone[alone["area_half_range_rel"] <= 0.10]
    summ["H5"] = {"cells_within_10pct": within[["ds_acc_K", "hc_acc"]].values.tolist(),
                  "single_constraints_within_10pct": [[None if pd.isna(a) else a, None if pd.isna(b) else b]
                                                      for a, b in alone_ok[["ds_acc_K", "hc_acc"]].values],
                  "unconstrained_half_range": float(pm[pm["ds_acc_K"].isna() & pm["hc_acc"].isna()]["area_half_range_rel"].iloc[0]),
                  # second definition (review): largest deviation of the area from the posterior-median design
                  "cells_maxdev_within_10pct": both[both["max_dev_from_median_design"] <= 0.10][["ds_acc_K", "hc_acc"]].values.tolist()}
    # supported if no single constraint reaches 10% and every passing pair needs offset <= 0.05 K and convection <= 10%
    summ["H5"]["supported"] = bool(len(alone_ok) == 0 and len(within) > 0
                                   and within["ds_acc_K"].max() <= 0.05 + 1e-9 and within["hc_acc"].max() <= 0.10 + 1e-9)
    for cname in CENT:
        g = GR[(GR["centre"] == cname) & GR["ds_acc_K"].notna() & GR["hc_acc"].notna()]
        summ["H5"][f"within_10pct_{cname}"] = g[g["area_half_range_rel"] <= 0.10][["ds_acc_K", "hc_acc"]].values.tolist()
        summ["H5"][f"within_20pct_{cname}"] = g[g["area_half_range_rel"] <= 0.20][["ds_acc_K", "hc_acc"]].values.tolist()
    json.dump(summ, open(os.path.join(WORK, f"idlim_summary{TAG}.json"), "w"), indent=1, default=float)
    log(json.dumps({k: summ[k] for k in ("H1", "H2")}, indent=1, default=float))
    log(json.dumps({k: v for k, v in summ["H5"].items() if k in ("supported", "unconstrained_half_range")}, default=float))
    log("done")


if __name__ == "__main__":
    main()
