"""SV1 step 4c: track two instruments over time; raw vs exponential smoothing vs constant-velocity Kalman.

--set dev tunes the settings and saves results/track_params.json; --set test only applies them.
All filters are causal. Speeds are pixels per frame (the video is not real time).
"""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

import sv1_common as C

ap = argparse.ArgumentParser()
ap.add_argument("--set", choices=["dev", "test"], required=True)
ap.add_argument("--pred", default="data/pred_full")
a = ap.parse_args()
CONF, FAR, PARAMS = 0.25, 300.0, Path("results/track_params.json")
BURSTS, N_BURST, SEED, LEAD = (5, 15, 30), 20, 2026, 60


def load(i, view="left"):
    g = np.load(f"data/labels/{i:06d}.npz")[view][1:]
    p = np.load(f"{a.pred}/{i:06d}.npz")
    c, k = p[f"{view}_conf"][1:], p[f"{view}_kpt"][1:]
    n = min(len(g), len(c))
    dets = [(k[t][np.nan_to_num(c[t]) >= CONF]) for t in range(n)]
    return g[:n], dets


def track(dets, method, p, drop=()):
    """-> positions (T, 2 tracks, 5, 2). method: raw | hold | ema | kalman. Tracks start sorted right, left."""
    T, out = len(dets), np.full((len(dets), 2, 5, 2), np.nan)
    x = None                                        # state (2, 5, 2) position, v velocity, P (2, 5, 3): Ppp, Ppv, Pvv
    for t in range(T):
        D = dets[t] if t not in drop else dets[t][:0]
        if x is None:
            if len(D) < 2:
                continue
            D = D[np.argsort(-D[:, :, 0].mean(1))][[0, -1]]
            x, v = D[..., :2].copy(), np.zeros((2, 5, 2))
            P = np.tile([p.get("r", 1.0), 0.0, 25.0], (2, 5, 1))
            bad = np.zeros((2, 5), int)
            out[t] = x
            continue
        if method == "kalman":
            x = x + v
            pp, pv, vv, q = P[..., 0], P[..., 1], P[..., 2], p["q"]
            P = np.stack([pp + 2 * pv + vv + q / 4, pv + vv + q / 2, vv + q], -1)
        got = np.zeros(2, bool)
        if len(D):
            cost = np.linalg.norm(x[:, None] - D[None, ..., :2], axis=-1).mean(-1)
            for m, j in zip(*linear_sum_assignment(cost)):
                if cost[m, j] > FAR:
                    continue
                got[m] = True
                z, w = D[j, :, :2], np.clip(D[j, :, 2], 0.1, 1)
                if method in ("raw", "hold"):
                    x[m] = z
                elif method == "ema":
                    x[m] = x[m] + p["alpha"] * (z - x[m])
                else:
                    r, e = p["r"] / w ** 2, z - x[m]
                    S = P[m, :, 0] + r
                    ok = (e ** 2).sum(-1) <= p["gate"] ** 2 * S
                    bad[m] = np.where(ok, 0, bad[m] + 1)
                    reset = bad[m] > 5                      # the filter has lost this point: restart on the detection
                    K1, K2 = P[m, :, 0] / S, P[m, :, 1] / S
                    x[m] = np.where(ok[:, None], x[m] + K1[:, None] * e, x[m])
                    v[m] = np.where(ok[:, None], v[m] + K2[:, None] * e, v[m])
                    pp, pv, vv = P[m].T
                    P[m] = np.where(ok[:, None], np.stack([(1 - K1) * pp, (1 - K1) * pv, vv - K2 * pv], -1), P[m])
                    x[m][reset], v[m][reset], P[m][reset], bad[m][reset] = z[reset], 0, [p["r"], 0, 25.0], 0
        out[t] = x
        if method == "raw":
            out[t, ~got] = np.nan
    return out


def arms(tr, g):
    """Track -> arm, from the first 50 frames (used for scoring only)."""
    n = 50
    c = np.array([[np.nanmedian(np.linalg.norm(tr[:n, m] - g[:n, k], axis=-1)) for k in range(2)] for m in range(2)])
    c = np.nan_to_num(c, nan=1e6)
    return [0, 1] if c[0, 0] + c[1, 1] <= c[0, 1] + c[1, 0] else [1, 0]


def second(x):
    return x[2:] - 2 * x[1:-1] + x[:-2]


def noise(x):
    x = x[np.isfinite(x)]
    return float(1.4826 * np.median(np.abs(x - np.median(x)))) if x.size else np.nan


def score(tr, g):
    order = arms(tr, g)
    d = tr[:, order] - g
    e = np.linalg.norm(d, axis=-1)
    near = np.linalg.norm(tr[:, :, None] - g[:, None], axis=-1)
    near = np.nanmean(np.where(np.isfinite(near), near, np.nan), -1) if np.isfinite(near).any() else near[..., 0]
    f = np.isfinite(near).all((1, 2))
    lab = np.where(near[f, 0, 0] + near[f, 1, 1] <= near[f, 0, 1] + near[f, 1, 0], 0, 1)
    tp = np.nanmean(e, -1) < 100
    return {"err": e, "median": float(np.nanmedian(e)), "p95": float(np.nanpercentile(e, 95)), "jitter": noise(second(d)),
            "switches": int(np.abs(np.diff(lab)).sum()), "IDF1": float(2 * tp.sum() / (tp.size + np.isfinite(tr[..., 0, 0]).sum()))}


def burst_errors(i, g, dets, P):
    rng, out = np.random.default_rng(SEED + i), {}
    for L in BURSTS:
        rows = {"hold": [], "kalman": []}
        for s in rng.integers(LEAD, len(g) - L, N_BURST):
            w = slice(s - LEAD, s + L)
            for m in rows:
                tr = track(dets[w], m, P.get(m, {}), drop=set(range(LEAD, LEAD + L)))
                if np.isfinite(tr[-1]).all():
                    e = np.linalg.norm(tr[:, arms(tr, g[w])] - g[w], axis=-1)[LEAD:]
                    rows[m].append(np.nanmedian(e))
        out[L] = {m: float(np.mean(x)) if x else np.nan for m, x in rows.items()}
    return out


ids = C.DEV_IDS if a.set == "dev" else C.TEST_IDS
data = {i: load(i) for i in ids}
Path("results").mkdir(exist_ok=True)


def pooled(method, p):
    s = [score(track(data[i][1], method, p), data[i][0]) for i in ids]
    return float(np.nanmedian(np.concatenate([q["err"].ravel() for q in s]))), float(np.mean([q["jitter"] for q in s]))


if a.set == "dev":
    raw_err, raw_jit = pooled("raw", {})
    r = float(np.median([noise(second(track(data[i][1], "raw", {}))) for i in ids]) ** 2 / 6)
    limit = 1.02 * raw_err
    best = {}
    grid = [("ema", {"alpha": x}) for x in (0.95, 0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3, 0.2)]
    grid += [("kalman", {"q": float(q * r), "r": r, "gate": g}) for q in np.logspace(-4, 1, 11) for g in (4.0, 8.0, 1e6)]
    for m, p in grid:
        e, j = pooled(m, p)
        if e <= limit and (m not in best or j < best[m][0]):
            best[m] = (j, e, p)
    P = {m: v[2] for m, v in best.items()}
    for m, fallback in (("ema", {"alpha": 1.0}), ("kalman", {"q": 10 * r, "r": r, "gate": 1e6})):
        if m not in P:
            print(f"NOTE: no {m} setting kept the error within 2 % of raw; using almost no smoothing")
            P[m] = fallback
    PARAMS.write_text(json.dumps(P, indent=1))
elif not PARAMS.exists():
    raise SystemExit("Run --set dev first: test must use settings tuned on dev.")
P = json.loads(PARAMS.read_text())

table, burst = {}, {}
Path("data/tracks").mkdir(parents=True, exist_ok=True)
for i in ids:                                       # both views, for the stereo step; row t = video frame t + 1
    keep = {}
    for s in ("left", "right"):
        g, dets = load(i, s)
        for m in ("raw", "kalman"):
            tr = track(dets, m, P.get(m, {}))
            keep[f"{s}_{m}"] = tr[:, arms(tr, g)]
    np.savez_compressed(f"data/tracks/{i:06d}.npz", **keep)
for i in ids:
    g, dets = data[i]
    table[i] = {m: {k: v for k, v in score(track(dets, m, P.get(m, {})), g).items() if k != "err"} for m in ("raw", "ema", "kalman")}
    table[i]["label_jitter"] = noise(second(g))
    burst[i] = burst_errors(i, g, dets, P)


def ci(x):
    x = np.asarray(x, float)
    b = np.random.default_rng(SEED).choice(x, (10000, len(x))).mean(1)
    return [round(float(v), 3) for v in (x.mean(), *np.percentile(b, [2.5, 97.5]))]


J = {m: np.array([table[i][m]["jitter"] for i in ids]) for m in ("raw", "ema", "kalman")}
E = {m: np.array([table[i][m]["median"] for i in ids]) for m in ("raw", "ema", "kalman")}
tests = {"jitter_change_kalman_vs_raw": ci(J["kalman"] / J["raw"] - 1), "error_change_kalman_vs_raw": ci(E["kalman"] / E["raw"] - 1),
         "jitter_px_kalman_minus_ema": ci(J["kalman"] - J["ema"]), "error_px_kalman_minus_ema": ci(E["kalman"] - E["ema"]),
         **{f"dropout_{L}_px_kalman_minus_hold": ci([burst[i][L]["kalman"] - burst[i][L]["hold"] for i in ids]) for L in BURSTS}}
Path(f"results/track_{a.set}.json").write_text(json.dumps({"params": P, "table": table, "burst": burst, "tests": tests}, indent=1))

print("\n" + "=" * 24 + " REPORT (paste this) " + "=" * 24)
print(f"tracking, {a.set}, left view, settings {json.dumps(P)}")
print(f"{'id':<8}{'jitter px: label':>17}{'raw':>7}{'ema':>7}{'kalman':>8} |{'median err: raw':>17}{'ema':>7}{'kalman':>8} |"
      f"{'switches':>9}{'IDF1':>7} |  dropout error hold/kalman at {', '.join(map(str, BURSTS))} frames")
for i in ids:
    t = table[i]
    print(f"{i:06d}  {t['label_jitter']:>17.2f}{t['raw']['jitter']:>7.2f}{t['ema']['jitter']:>7.2f}{t['kalman']['jitter']:>8.2f} |"
          f"{t['raw']['median']:>17.2f}{t['ema']['median']:>7.2f}{t['kalman']['median']:>8.2f} |"
          f"{t['kalman']['switches']:>9}{t['kalman']['IDF1']:>7.3f} |  "
          + "  ".join(f"{burst[i][L]['hold']:.1f}/{burst[i][L]['kalman']:.1f}" for L in BURSTS))
print("mean over trajectories [95 % bootstrap interval]" + (" (dev: tuning set, not a result)" if a.set == "dev" else ""))
for k, v in tests.items():
    print(f"  {k}: {v[0]} [{v[1]}, {v[2]}]")
