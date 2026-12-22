"""SV1 step 5: wall-clock time per stage for one stereo pair at a time, on CPU and Apple GPU (MPS).

Pipeline S1: resize both views -> detect both -> associate + Kalman (2 views) -> triangulate.
Pipeline S2: resize left -> detect left -> associate + Kalman (1 view) -> rectify + SGBM -> depth at the keypoints.
Video decoding is timed separately; camera and display delay are not included. Uses a dev video: speed, not accuracy.
"""
import argparse
import json
import platform
import subprocess
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import ultralytics
from scipy.optimize import linear_sum_assignment
from ultralytics import YOLO

import sv1_common as C

ap = argparse.ArgumentParser()
ap.add_argument("--weights", default="runs/pose26n_512_full/best_pose.pt")
ap.add_argument("--id", type=int, default=5)
ap.add_argument("--imgsz", type=int, default=512)
ap.add_argument("--pairs", type=int, default=500)
ap.add_argument("--warmup", type=int, default=20)
ap.add_argument("--resize", choices=["area960", "fast"], default="area960")
ap.add_argument("--budget-ms", type=float, default=33.3)
a = ap.parse_args()
IMG, CONF = ((960, 676) if a.resize == "area960" else (512, 361)), 0.25
P = json.loads(Path("results/track_params.json").read_text())["kalman"]
SG = json.loads(Path("results/sgbm_params.json").read_text())


class Kalman:
    """Frame-by-frame version of the filter in track.py (checked below against its saved output)."""

    def __init__(self):
        self.x = None

    def step(self, D):
        if self.x is None:
            if len(D) < 2:
                return None
            D = D[np.argsort(-D[:, :, 0].mean(1))][[0, -1]]
            self.x, self.v = D[..., :2].copy(), np.zeros((2, 5, 2))
            self.P, self.bad = np.tile([P["r"], 0.0, 25.0], (2, 5, 1)), np.zeros((2, 5), int)
            return self.x.copy()
        self.x = self.x + self.v
        pp, pv, vv, q = self.P[..., 0], self.P[..., 1], self.P[..., 2], P["q"]
        self.P = np.stack([pp + 2 * pv + vv + q / 4, pv + vv + q / 2, vv + q], -1)
        if len(D):
            cost = np.linalg.norm(self.x[:, None] - D[None, ..., :2], axis=-1).mean(-1)
            for m, j in zip(*linear_sum_assignment(cost)):
                if cost[m, j] > 300:
                    continue
                z, w = D[j, :, :2], np.clip(D[j, :, 2], 0.1, 1)
                r, e = P["r"] / w ** 2, z - self.x[m]
                pp, pv, vv = self.P[m].T.copy()
                S = pp + r
                ok = (e ** 2).sum(-1) <= P["gate"] ** 2 * S
                self.bad[m] = np.where(ok, 0, self.bad[m] + 1)
                K1, K2, o = pp / S, pv / S, ok[:, None]
                self.x[m] = np.where(o, self.x[m] + K1[:, None] * e, self.x[m])
                self.v[m] = np.where(o, self.v[m] + K2[:, None] * e, self.v[m])
                self.P[m] = np.where(o, np.stack([(1 - K1) * pp, (1 - K1) * pv, vv - K2 * pv], -1), self.P[m])
                lost = self.bad[m] > 5
                self.x[m][lost], self.v[m][lost], self.P[m][lost], self.bad[m][lost] = z[lost], 0, [P["r"], 0, 25.0], 0
        return self.x.copy()


def detections(r):
    c, k = r.boxes.conf.cpu().numpy(), r.keypoints.data.cpu().numpy()
    k = k[c >= CONF].astype(float)
    k[..., 0] *= C.W / IMG[0]
    k[..., 1] *= C.H / IMG[1]
    return k


folder = Path("data/raw") / f"{a.id:06d}"
cal = C.load_calib(folder / "StereoCalibrationDVRK.ini")
rec = C.rectification(cal)
maps = [cv2.initUndistortRectifyMap(cal["K" + n], cal["D" + n], rec["R" + n], rec["P" + n][:, :3], (C.W, C.H), cv2.CV_16SC2) for n in "12"]
b = SG["block"]
sgbm = cv2.StereoSGBM_create(minDisparity=16, numDisparities=176, blockSize=b, P1=8 * b * b, P2=32 * b * b, disp12MaxDiff=2,
                             uniquenessRatio=SG["unique"], speckleWindowSize=100, speckleRange=2, mode=cv2.STEREO_SGBM_MODE_SGBM_3WAY)
now = time.perf_counter


def run(dev, kind, n_pairs):
    model = YOLO(a.weights)
    v = [cv2.VideoCapture(str(folder / f"{s}_video.mp4")) for s in ("left", "right")]
    [q.read() for q in v]                           # frame 0 is not used anywhere
    F, T, out = [Kalman(), Kalman()], [], []
    for n in range(a.warmup + n_pairs):
        t0 = now()
        im = [q.read()[1] for q in v]
        if im[0] is None or im[1] is None:
            break
        t1 = now()
        use = im if kind == "S1" else im[:1]
        small = [C.shrink(x, a.resize) for x in use]
        t2 = now()
        D = [detections(r) for r in model.predict(small, imgsz=a.imgsz, device=dev, conf=0.05, max_det=4, verbose=False)]
        t3 = now()
        X = [f.step(d) for f, d in zip(F, D)]
        t4 = now()
        if X[0] is not None and X[-1] is not None:
            if kind == "S1":
                C.triangulate(X[0], X[1], cal, rec)
            else:
                g = [cv2.cvtColor(cv2.remap(x, *m, cv2.INTER_LINEAR), cv2.COLOR_BGR2GRAY) for x, m in zip(im, maps)]
                d = sgbm.compute(*g)
                for x, y in C.rectify_points(X[0], cal, rec, "left").reshape(-1, 2):
                    if np.isfinite(x) and 0 <= x < C.W and 0 <= y < C.H:
                        w = d[max(int(y) - 4, 0):int(y) + 5, max(int(x) - 4, 0):int(x) + 5]
                        w = w[w >= 256]
                        np.median(w) if w.size else None
        t5 = now()
        out.append((D, X))
        if n >= a.warmup:
            T.append([t1 - t0, t2 - t1, t3 - t2, t4 - t3, t5 - t4, t5 - t1])
    [q.release() for q in v]
    return np.array(T) * 1e3, out


STAGES = ["decode video (not counted)", "resize", "detect", "associate + Kalman", "3D", "TOTAL without decoding"]
chip = platform.processor()
if platform.system() == "Darwin":
    chip = subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True, text=True).stdout.strip()
devs = (["mps"] if torch.backends.mps.is_available() else []) + ["cpu"]
res, keep = {}, {}
for dev in devs:
    for kind in (("S1", "S2") if a.resize == "area960" else ("S1",)):
        T, out = run(dev, kind, a.pairs)
        res[f"{dev}_{kind}"] = {s: {"median_ms": round(float(np.median(T[:, j])), 2), "p95_ms": round(float(np.percentile(T[:, j], 95)), 2)}
                                for j, s in enumerate(STAGES)}
        if kind == "S1":
            keep[dev] = out
        print(f"{dev} {kind} done", flush=True)

checks = {}
f = Path(f"data/tracks/{a.id:06d}.npz")
if f.exists() and a.resize == "area960":
    ref = np.load(f)["left_kalman"]
    o = keep[devs[0]]
    d = [np.abs(np.sort(o[t][1][0].reshape(-1)) - np.sort(ref[t].reshape(-1))).max() for t in range(min(len(o), len(ref))) if o[t][1][0] is not None]
    checks["online_vs_saved_tracks_px_median_max"] = [round(float(np.median(d)), 3), round(float(np.max(d)), 3)]
if len(devs) == 2:
    d, differ = [], 0
    for x, y in zip(keep["mps"], keep["cpu"]):
        p, q = x[0][0], y[0][0]
        differ += len(p) != len(q)
        if len(p) == len(q) and len(p):
            p, q = (z[np.argsort(z[:, :, 0].mean(1))] for z in (p, q))
            d.append(np.linalg.norm(p[..., :2] - q[..., :2], axis=-1).max())
    checks["mps_vs_cpu_px_p99_max"] = [round(float(np.percentile(d, 99)), 3), round(float(np.max(d)), 3)]
    checks["frames_with_different_count"] = differ

rep = {"chip": chip, "macos": platform.mac_ver()[0], "torch": torch.__version__, "ultralytics": ultralytics.__version__, "opencv": cv2.__version__,
       "resize": a.resize, "imgsz": a.imgsz, "pairs": a.pairs, "timing": res, "checks": checks}
Path("results/timing.json" if a.resize == "area960" else "results/timing_fast.json").write_text(json.dumps(rep, indent=1))
print("\n" + "=" * 24 + " REPORT (paste this) " + "=" * 24)
print(f"{chip} | macOS {rep['macos']} | torch {torch.__version__} | {a.imgsz} px | {a.pairs} stereo pairs, one at a time")
print(f"{'ms: median / 95th percentile':<30}" + "".join(f"{k:>18}" for k in res))
for s in STAGES:
    print(f"{s:<30}" + "".join("{:>18}".format("{:.1f} / {:.1f}".format(r[s]["median_ms"], r[s]["p95_ms"])) for r in res.values()))
print(f"{'stereo pairs per second':<30}" + "".join("{:>18}".format("{:.1f}".format(1000 / r[STAGES[-1]]["median_ms"])) for r in res.values()))
main = res[f"{devs[0]}_S1"][STAGES[-1]]["p95_ms"]
print(f"RULE: 95th percentile of S1 on {devs[0]} <= {a.budget_ms} ms: {'PASS' if main <= a.budget_ms else 'FAIL'} ({main:.1f} ms)")
print("checks:", json.dumps(checks))
