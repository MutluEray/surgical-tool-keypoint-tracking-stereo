"""SV1 step 4b: 2D keypoint accuracy, and how close each trajectory's poses are to the training poses.

Own OKS-mAP (COCO form, scale^2 = 0.53 x padded keypoint box). Frame 0 is excluded. Only labelled points are scored.
"""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

import sv1_common as C

ap = argparse.ArgumentParser()
ap.add_argument("--set", choices=["dev", "test"], required=True)
ap.add_argument("--view", choices=["left", "right"], default="left")
ap.add_argument("--pred", default="data/pred_full")
a = ap.parse_args()
THR = np.arange(0.5, 0.96, 0.05)
CONF = 0.25


def frames(i):
    """Yield (gt (2,5,2), det conf (n,), det kpts (n,5,2)) for frames 1..N."""
    g = np.load(f"data/labels/{i:06d}.npz")[a.view]
    p = np.load(f"{a.pred}/{i:06d}.npz")
    c, k = p[f"{a.view}_conf"], p[f"{a.view}_kpt"][..., :2]
    for t in range(1, min(len(g), len(c))):
        ok = np.isfinite(c[t])
        yield g[t], c[t][ok], k[t][ok]


def oks(g, d, sigma):
    b, vis = C.kpt_box(g), np.isfinite(g[:, 0])
    if b is None:
        return None
    s2 = 0.53 * (b[2] - b[0]) * (b[3] - b[1])
    e = ((d[:, vis] - g[vis]) ** 2).sum(-1) / (2 * s2 * (2 * sigma) ** 2)
    return np.exp(-e).mean(1)


def mean_ap(ids, sigma):
    score, hit, n_gt = [], [], 0
    for i in ids:
        for G, c, D in frames(i):
            O = [o for o in (oks(g, D, sigma) for g in G) if o is not None]
            n_gt += len(O)
            taken = np.zeros((len(O), len(THR)), bool)
            for j in np.argsort(-c):
                h = np.zeros(len(THR), bool)
                for q, th in enumerate(THR):
                    cand = [(O[m][j], m) for m in range(len(O)) if not taken[m, q] and O[m][j] >= th]
                    if cand:
                        taken[max(cand)[1], q] = h[q] = True
                score.append(c[j])
                hit.append(h)
    if not score:
        return 0.0, 0.0
    hit = np.array(hit)[np.argsort(-np.array(score), kind="stable")]
    tp = hit.cumsum(0)
    rec, prec = tp / n_gt, tp / np.arange(1, len(hit) + 1)[:, None]
    prec = np.maximum.accumulate(prec[::-1])[::-1]
    ap_ = []
    for q in range(len(THR)):
        idx = np.searchsorted(rec[:, q], np.linspace(0, 1, 101))
        ap_.append(np.mean([prec[x, q] if x < len(prec) else 0 for x in idx]))
    return float(np.mean(ap_)), float(ap_[0])


def errors(i):
    """Pixel error (frames, arm, keypoint), inf = instrument missed, NaN = unlabelled; box side; swapped-tip version."""
    E, S, side = [], [], []
    for G, c, D in frames(i):
        D = D[c >= CONF]
        e, sw = np.full((2, 5), np.inf), np.full((2, 5), np.inf)
        if len(D):
            cost = np.array([[np.nanmean(np.linalg.norm(d - g, axis=-1)) if np.isfinite(g).any() else 1e6
                              for d in D] for g in G])
            for m, j in zip(*linear_sum_assignment(cost)):
                if cost[m, j] < 300:
                    e[m] = np.linalg.norm(D[j] - G[m], axis=-1)
                    alt = np.linalg.norm(D[j][[0, 1, 2, 4, 3]] - G[m], axis=-1)
                    sw[m] = alt if np.nansum(alt[3:]) < np.nansum(e[m][3:]) else e[m]
        nan = ~np.isfinite(G[..., 0])
        e[nan] = sw[nan] = np.nan
        E.append(e)
        S.append(sw)
        side.append([np.nanmax(np.nanmax(g, 0) - np.nanmin(g, 0)) if np.isfinite(g).any() else np.nan for g in G])
    return np.array(E), np.array(S), np.array(side)


def summary(E, S, side):
    ok = ~np.isnan(E)
    lim = 0.1 * side[..., None] * np.ones(5)
    tip, tip_sw = E[..., 3:][ok[..., 3:]], S[..., 3:][ok[..., 3:]]
    return {"PCK@0.1": float((E[ok] <= lim[ok]).mean()), "missed": float(np.isinf(E[ok]).mean()),
            "median_px": float(np.median(E[ok])), "p95_px": float(np.percentile(E[ok], 95, method="lower")),
            "per_keypoint_median_px": {n: round(float(np.median(E[..., j][ok[..., j]])), 2) for j, n in enumerate(C.KPT_NAMES)},
            "tip_median_px": float(np.median(tip)), "tip_median_px_swap_allowed": float(np.median(tip_sw))}


ids = C.DEV_IDS if a.set == "dev" else C.TEST_IDS
groups = {"dev": C.DEV_IDS} if a.set == "dev" else {**C.TEST_GROUPS, "authors_paper_20_29": list(range(20, 30)), "all_test": C.TEST_IDS}
cache = {i: errors(i) for i in ids}
train = np.concatenate([np.load(f"data/labels/{i:06d}.npz")["left"][10::10] for i in C.TRAIN_IDS])
train = train[np.isfinite(train).all((1, 2, 3))].reshape(-1, 20)
res = {"set": a.set, "view": a.view, "trajectories": {}, "groups": {}}
for i in ids:
    r = summary(*cache[i])
    r["mAP"], r["mAP50"] = mean_ap([i], C.OKS_SIGMA)
    g = np.load(f"data/labels/{i:06d}.npz")["left"][5::20]
    g = g[np.isfinite(g).all((1, 2, 3))].reshape(-1, 20)
    r["nearest_training_pose_px"] = float(np.median([np.sqrt(((train - x) ** 2).mean(1) * 2).min() for x in g])) if len(g) else None
    res["trajectories"][f"{i:06d}"] = r
for n, l in groups.items():
    r = summary(*(np.concatenate([cache[i][q] for i in l]) for q in range(3)))
    r["mAP"], r["mAP50"] = mean_ap(l, C.OKS_SIGMA)
    r["mAP_lenient_0.2"] = mean_ap(l, 0.2)[0]
    r["mAP_strict_0.025"] = mean_ap(l, 0.025)[0]
    res["groups"][n] = r
if a.set == "test":                                 # descriptive contrasts, needle drivers only
    def lnd(l):
        x = [tuple(q[:, m:m + 1] for q in cache[i]) for i in l for m in range(2) if C.TRAJ[i][m] == "LND"]
        return summary(*(np.concatenate([y[q] for y in x]) for q in range(3)))
    res["needle_drivers_only"] = {n: lnd(l) for n, l in C.TEST_GROUPS.items()}
Path("results").mkdir(exist_ok=True)
tag = "" if a.pred == "data/pred_full" else "_" + Path(a.pred).name
Path(f"results/eval2d_{a.set}_{a.view}{tag}.json").write_text(json.dumps(res, indent=1))

print("\n" + "=" * 24 + " REPORT (paste this) " + "=" * 24)
print(f"2D accuracy, {a.set}, {a.view} view")
print(f"{'id':<8}{'instruments':<26}{'mAP':>6}{'PCK':>7}{'missed':>8}{'median':>8}{'p95 px':>8}{'nearest train pose':>20}")
for k, r in res["trajectories"].items():
    T = C.TRAJ[int(k)]
    near = r["nearest_training_pose_px"]
    print(f"{k:<8}{T[0] + '/' + T[1]:<26}{r['mAP']:>6.3f}{r['PCK@0.1']:>7.3f}{r['missed']:>8.1%}{r['median_px']:>8.2f}{r['p95_px']:>8.1f}"
          f"{(f'{near:.1f} px' if near is not None else '-'):>20}")
for part in ("groups", "needle_drivers_only"):
    for n, r in res.get(part, {}).items():
        print(f"\n[{part}: {n}]")
        for k, v in r.items():
            print(f"  {k}: {v if isinstance(v, dict) else round(v, 3)}")
