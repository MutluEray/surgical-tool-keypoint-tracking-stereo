"""SV1 exploratory (written after the test was seen): how much of the 2D error is a fixed offset of the labelled spot?

Per trajectory, arm and keypoint, the median offset is measured in the tool's own frame (along the wrist-jaw axis and
across it) on frames 1-500, removed, and the error is read on frames 501-1000. It uses test labels: a diagnosis, not a score.
"""
import json
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

import sv1_common as C

out = {}
for i in C.DEV_IDS + C.TEST_IDS:
    g = np.load(f"data/labels/{i:06d}.npz")["left"]
    p = np.load(f"data/pred_full/{i:06d}.npz")
    c, k = p["left_conf"], p["left_kpt"][..., :2]
    n = min(len(g), len(c))
    E = np.full((n, 2, 5, 2), np.nan)
    for t in range(1, n):
        D = k[t][np.nan_to_num(c[t]) >= 0.25]
        if not len(D):
            continue
        cost = np.array([[np.nanmean(np.linalg.norm(d - q, axis=-1)) if np.isfinite(q).any() else 1e6 for d in D] for q in g[t]])
        for m, j in zip(*linear_sum_assignment(cost)):
            u = g[t, m, 2] - g[t, m, 1]
            u = u / np.linalg.norm(u)
            e = D[j] - g[t, m]
            E[t, m] = np.stack([e @ u, e @ np.array([-u[1], u[0]])], -1)
    h, arms = n // 2, []
    for m in range(2):
        o = np.nanmedian(E[:h, m], 0)
        a, b = np.linalg.norm(E[h:, m], axis=-1), np.linalg.norm(E[h:, m] - o, axis=-1)
        arms.append({"tool": C.TRAJ[i][m], "offset_px": np.round(np.linalg.norm(o, axis=-1), 1).tolist(),
                     "before": float(np.nanmedian(a)), "after": float(np.nanmedian(b)), "a": a, "b": b})
    A, B = (np.concatenate([x[q] for x in arms]) for q in "ab")
    for x in arms:
        del x["a"], x["b"]
    out[f"{i:06d}"] = {"set": "dev" if i in C.DEV_IDS else "test", "before": float(np.nanmedian(A)), "after": float(np.nanmedian(B)), "arms": arms}
Path("results/offset.json").write_text(json.dumps(out, indent=1))
print("\n" + "=" * 24 + " REPORT (paste this) " + "=" * 24)
print("EXPLORATORY. Median 2D error in px on frames 501-1000: as measured -> after removing each tool's fixed offset")
for k, r in out.items():
    print(f"{r['set']:<5}{k}  {r['before']:5.1f} -> {r['after']:5.1f}   " + "   ".join(
        f"{x['tool']:<12} {x['before']:4.1f} -> {x['after']:4.1f}, offsets {x['offset_px']}" for x in r["arms"]))
for s in ("dev", "test"):
    v = [(r["before"], r["after"]) for r in out.values() if r["set"] == s]
    print(f"mean over {s} trajectories: {np.mean([x[0] for x in v]):.1f} -> {np.mean([x[1] for x in v]):.1f} px")
