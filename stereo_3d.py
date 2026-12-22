"""SV1 step 4d: keypoints in 3D (mm), from two detections (S1) or one detection + dense matching (S2).

S1 raw / kalman: detect (and track) in both views, triangulate.  S2: detect left, depth from OpenCV SGBM.
Reference: triangulated labels. Secondary: dVRK kinematics after a rigid fit on the first half, tested on the second.
Shaft keypoint left out (often unlabelled). --set dev tunes SGBM; --set test only applies the saved setting.
"""
import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np

import sv1_common as C

ap = argparse.ArgumentParser()
ap.add_argument("--set", choices=["dev", "test"], required=True)
ap.add_argument("--ids", type=int, nargs="+")
ap.add_argument("--every", type=int, default=10, help="dense matching on every n-th frame")
a = ap.parse_args()
KP, TIP = [1, 2, 3, 4], [2, 3]                      # wrist, jaw_base, tip_a, tip_b; tips inside KP
ZMIN, ZMAX, ROW_BAD = 60.0, 300.0, 10.0
PARAMS, SEED = Path("results/sgbm_params.json"), 2026
GRID = [{"block": b, "unique": u} for b in (5, 9) for u in (5, 15)]


def matcher(p):
    b = p["block"]
    return cv2.StereoSGBM_create(minDisparity=16, numDisparities=176, blockSize=b, P1=8 * b * b, P2=32 * b * b, disp12MaxDiff=2,
                                 uniquenessRatio=p["unique"], speckleWindowSize=100, speckleRange=2, mode=cv2.STEREO_SGBM_MODE_SGBM_3WAY)


def rigid(A, B):
    """Rotation and translation (no scale) that best map A to B."""
    ca, cb = A.mean(0), B.mean(0)
    U, _, Vt = np.linalg.svd((A - ca).T @ (B - cb))
    R = Vt.T @ np.diag([1, 1, np.sign(np.linalg.det(Vt.T @ U.T))]) @ U.T
    return R, cb - R @ ca


def kin_error(X, K):
    """X (T, 3) measured, K (T, 3) robot positions in mm -> median distance on the second half."""
    ok, h = np.isfinite(X).all(1) & (X[:, 2] > ZMIN) & (X[:, 2] < ZMAX), len(X) // 2
    f, s = ok & (np.arange(len(X)) < h), ok & (np.arange(len(X)) >= h)
    if f.sum() < 50 or s.sum() < 50:
        return None
    use = f.copy()
    for _ in range(3):                              # refit without the worst points
        R, t = rigid(K[use], X[use])
        e = np.linalg.norm(K @ R.T + t - X, axis=1)
        use = f & (e < 3 * np.median(e[f]) + 1e-9)
    return float(np.median(e[s]))


def jaw(X):
    u, v = X[..., 2, :] - X[..., 1, :], X[..., 3, :] - X[..., 1, :]
    c = (u * v).sum(-1) / np.linalg.norm(u, axis=-1) / np.linalg.norm(v, axis=-1)
    return np.arccos(np.clip(c, -1, 1))


def second(x):
    return x[2:] - 2 * x[1:-1] + x[:-2]


def spread(x):
    x = x[np.isfinite(x)]
    return float(1.4826 * np.median(np.abs(x - np.median(x))))


def dense(i, cal, rec, left, params):
    """S2 for each SGBM setting: {name: X (n, 2, 4, 3)} on every n-th frame, plus the frame rows."""
    m = [cv2.initUndistortRectifyMap(cal["K" + n], cal["D" + n], rec["R" + n], rec["P" + n][:, :3], (C.W, C.H), cv2.CV_16SC2) for n in "12"]
    L, f, fB = rec["P1"], rec["P1"][0, 0], -rec["P2"][0, 3]
    shift = rec["P1"][0, 2] - rec["P2"][0, 2]
    v = [cv2.VideoCapture(str(Path("data/raw") / f"{i:06d}" / f"{s}_video.mp4")) for s in ("left", "right")]
    pts, t, rows, out, ms = C.rectify_points(left, cal, rec, "left"), 0, [], [[] for _ in params], []
    sg = [matcher(p) for p in params]
    while v[0].grab() and v[1].grab():
        r = t - 1                                   # row 0 of the tracks = video frame 1
        if t >= 1 and r % a.every == 0 and r < len(pts):
            im = [cv2.cvtColor(cv2.remap(q.retrieve()[1], *mm, cv2.INTER_LINEAR), cv2.COLOR_BGR2GRAY) for q, mm in zip(v, m)]
            rows.append(r)
            for n, s in enumerate(sg):
                t0 = time.perf_counter()
                d = s.compute(*im).astype(np.float32) / 16
                ms.append((time.perf_counter() - t0) * 1e3)
                X = np.full((2, len(KP), 3), np.nan)
                for arm in range(2):
                    for j in range(len(KP)):
                        x, y = pts[r, arm, KP[j]]
                        if not (np.isfinite(x) and 0 <= x < C.W and 0 <= y < C.H):
                            continue
                        w = d[max(int(y) - 4, 0):int(y) + 5, max(int(x) - 4, 0):int(x) + 5]
                        w = w[w >= 16]
                        if w.size:
                            Z = fB / (float(np.median(w)) - shift)
                            X[arm, j] = [(x - L[0, 2]) * Z / f, (y - L[1, 2]) * Z / f, Z]
                out[n].append(X)
        t += 1
    [q.release() for q in v]
    return np.array(rows), [np.array(o) for o in out], float(np.median(ms))


ids = a.ids or (C.DEV_IDS if a.set == "dev" else C.TEST_IDS)
if a.set == "test" and not PARAMS.exists():
    raise SystemExit("Run --set dev first: test must use the matcher setting chosen on dev.")
params = GRID if a.set == "dev" else [json.loads(PARAMS.read_text())]
Path("results").mkdir(exist_ok=True)
ga = Path("data/gripper_angle.yaml")
if not ga.exists():
    import requests
    q = requests.get("https://raw.githubusercontent.com/zijianwu1231/SurgPose/main/gripper_angle.yaml", timeout=60)
    q.raise_for_status()
    ga.write_bytes(q.content)
grip = C.read_yaml(ga)

data = {}
for i in ids:
    t0, folder = time.time(), Path("data/raw") / f"{i:06d}"
    cal = C.load_calib(folder / "StereoCalibrationDVRK.ini")
    rec = C.rectification(cal)
    lab, tr = np.load(f"data/labels/{i:06d}.npz"), np.load(f"data/tracks/{i:06d}.npz")
    n = min(len(lab["left"]) - 1, len(tr["left_raw"]), len(tr["right_raw"]))
    G, dy = C.triangulate(lab["left"][1:n + 1], lab["right"][1:n + 1], cal, rec)
    bad = np.abs(dy) > ROW_BAD
    G[bad] = np.nan
    X = {m: C.triangulate(tr[f"left_{m}"][:n], tr[f"right_{m}"][:n], cal, rec)[0][:, :, KP] for m in ("raw", "kalman")}
    rows, S2, ms = dense(i, cal, rec, tr["left_raw"][:n], params)
    cp = C.frame_entries(C.read_yaml(folder / "api_cp_data.yaml"))[1:n + 1]
    kin = np.array([[f[m]["t"] for m in C.ARMS] for f in cp], float).reshape(len(cp), 2, 3)
    if np.ptp(kin, axis=0).max() < 1:               # metres -> mm
        kin *= 1000
    g = np.array([grip[f"{i:06d}"][m][:n] for m in C.ARMS], float).T
    data[i] = dict(G=G[:, :, KP], X=X, rows=rows, S2=S2, kin=kin, grip=g, ms=ms, bad=float(bad[:, :, KP].mean()))
    print(f"{i:06d}: {len(rows)} dense frames, {time.time() - t0:.0f} s", flush=True)


def err(P, G):
    return np.linalg.norm(P - G, axis=-1)


if a.set == "dev":
    sc = []
    for q, p in enumerate(params):
        e = np.concatenate([err(d["S2"][q], d["G"][d["rows"]]).ravel() for d in data.values()])
        lab_ok = np.concatenate([np.isfinite(d["G"][d["rows"]][..., 0]).ravel() for d in data.values()])
        cov = float(np.isfinite(e[lab_ok]).mean())
        med = float(np.median(np.where(np.isfinite(e[lab_ok]), e[lab_ok], np.inf)))   # a missing depth counts as a miss
        sc.append((med, q, cov))
        print(f"  SGBM {p}: median {med:.2f} mm (missing counted as wrong), depth found {cov:.1%}")
    pick = min(sc)[1]
    PARAMS.write_text(json.dumps(params[pick]))
else:
    pick = 0

res = {}
for i, d in data.items():
    G, r = d["G"], d["rows"]
    s2 = d["S2"][pick]
    both = np.isfinite(err(s2, G[r])) & np.isfinite(err(d["X"]["raw"][r], G[r]))
    e = {m: err(d["X"][m], G) for m in d["X"]}
    q = {"label_row_error_over_10px": d["bad"], "sgbm_ms": d["ms"]}
    for m in e:
        q[f"S1_{m}"] = {"median_mm": float(np.nanmedian(e[m])), "p95_mm": float(np.nanpercentile(e[m], 95)),
                        "tip_median_mm": float(np.nanmedian(e[m][..., TIP])),
                        "depth_median_mm": float(np.nanmedian(np.abs(d["X"][m] - G)[..., 2])),
                        "depth_jitter_mm": spread(second((d["X"][m] - G)[..., 2]))}
    q["label_depth_jitter_mm"] = spread(second(G[..., 2]))
    x2, x1 = err(s2, G[r])[..., TIP], e["raw"][r][..., TIP]
    q["tips_same_frames"] = {"S1_mm": float(np.median(x1[both[..., TIP]])) if both[..., TIP].any() else np.nan,
                             "S2_mm": float(np.median(x2[both[..., TIP]])) if both[..., TIP].any() else np.nan,
                             "S2_depth_found": float(np.isfinite(x2[np.isfinite(G[r][..., TIP, 0])]).mean())}
    link = np.linalg.norm(G[:, :, 0] - G[:, :, 1], axis=-1)
    q["wrist_jaw_length_mm_median_spread"] = [[round(float(np.nanmedian(link[:, m])), 2), round(spread(link[:, m]), 2)] for m in range(2)]
    q["kinematics_mm"] = {}
    for name, P in (("labels", G), ("S1_raw", d["X"]["raw"]), ("S1_kalman", d["X"]["kalman"])):
        v = [kin_error(P[:, m, 1], d["kin"][:, m]) for m in range(2)] + [kin_error(P[:, m, 2:4].mean(1), d["kin"][:, m]) for m in range(2)]
        q["kinematics_mm"][name] = {"jaw_base": v[:2], "tip_midpoint": v[2:]}
    q["jaw_angle"] = {}
    for name, P in (("labels", G), ("S1_raw", d["X"]["raw"]), ("S1_kalman", d["X"]["kalman"])):
        o = []
        for m in range(2):
            z, w = jaw(P[:, m]), d["grip"][:, m]
            k = min(len(z), len(w))
            ok = np.isfinite(z[:k]) & np.isfinite(w[:k])
            o.append([float(np.corrcoef(z[:k][ok], w[:k][ok])[0, 1]) if ok.sum() > 10 and np.std(w[:k][ok]) > 0 else None,
                      float(np.degrees(np.median(np.abs(z[:k][ok] - w[:k][ok])))) if ok.any() else None])
        q["jaw_angle"][name] = o
    res[i] = q


def ci(x):
    x = np.asarray(x, float)
    b = np.random.default_rng(SEED).choice(x, (10000, len(x))).mean(1)
    return [round(float(v), 3) for v in (x.mean(), *np.percentile(b, [2.5, 97.5]))]


tests = {"tip_error_mm_S1_minus_S2": ci([q["tips_same_frames"]["S1_mm"] - q["tips_same_frames"]["S2_mm"] for q in res.values()]),
         "tip_error_mm_kalman_minus_raw": ci([q["S1_kalman"]["tip_median_mm"] - q["S1_raw"]["tip_median_mm"] for q in res.values()]),
         "depth_jitter_change_kalman_vs_raw": ci([q["S1_kalman"]["depth_jitter_mm"] / q["S1_raw"]["depth_jitter_mm"] - 1 for q in res.values()])}
Path(f"results/stereo_{a.set}.json").write_text(json.dumps({"sgbm": params[pick], "trajectories": res, "tests": tests}, indent=1))

f1 = lambda x: "-" if x is None else f"{x:.1f}"
f2 = lambda x: "-" if x is None else f"{x:.2f}"
print("\n" + "=" * 24 + " REPORT (paste this) " + "=" * 24)
print(f"3D, {a.set}, SGBM {params[pick]}, {np.median([q['sgbm_ms'] for q in res.values()]):.0f} ms per frame")
print("error in mm vs triangulated labels; S1 = detections in both views, S2 = left detection + SGBM")
print(f"{'id':<8}{'S1 median':>10}{'p95':>7}{'tips':>7}{'depth':>7} |{'kalman: tips':>13}{'depth':>7} |{'same frames: S1':>16}{'S2':>7}{'S2 found':>10} |"
      f"{'depth jitter: label':>20}{'raw':>6}{'kalman':>8}")
for i, q in res.items():
    r, k, s = q["S1_raw"], q["S1_kalman"], q["tips_same_frames"]
    print(f"{i:06d}  {r['median_mm']:>10.2f}{r['p95_mm']:>7.1f}{r['tip_median_mm']:>7.2f}{r['depth_median_mm']:>7.2f} |{k['tip_median_mm']:>13.2f}{k['depth_median_mm']:>7.2f} |"
          f"{s['S1_mm']:>16.2f}{s['S2_mm']:>7.2f}{s['S2_depth_found']:>10.0%} |{q['label_depth_jitter_mm']:>20.2f}{r['depth_jitter_mm']:>6.2f}{k['depth_jitter_mm']:>8.2f}")
print("\nvs robot kinematics, mm on the second half (PSM1/PSM3), and jaw angle: correlation, median difference in degrees")
for i, q in res.items():
    print(f"{i:06d}  link length wrist-jaw median, spread {q['wrist_jaw_length_mm_median_spread']}, labels dropped {q['label_row_error_over_10px']:.1%}")
    for n in ("labels", "S1_raw", "S1_kalman"):
        v, w = q["kinematics_mm"][n], q["jaw_angle"][n]
        print(f"    {n:<10} jaw base {'/'.join(map(f1, v['jaw_base'])):<10} tip midpoint {'/'.join(map(f1, v['tip_midpoint'])):<10} "
              f"jaw angle {' | '.join(f'{f2(c)}, {f1(m)}' for c, m in w)}")
print("mean over trajectories [95 % bootstrap interval]" + (" (dev: tuning set, not a result)" if a.set == "dev" else ""))
for k, v in tests.items():
    print(f"  {k}: {v[0]} [{v[1]}, {v[2]}]")
