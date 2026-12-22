"""SV1 step 0b: how fast does a small YOLO-pose model train and run on this Mac, and does MPS agree with CPU?

Needs step0_data_gate.py first. This is a timing test: accuracy printed here means nothing.
"""
import argparse
import json
import platform
import shutil
import subprocess
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import ultralytics
from ultralytics import YOLO

import sv1_common as C

ap = argparse.ArgumentParser()
ap.add_argument("--raw", default="data/raw")
ap.add_argument("--train-id", type=int, default=0)
ap.add_argument("--val-id", type=int, default=23)
ap.add_argument("--model", default="yolo26n-pose.pt")
ap.add_argument("--imgsz", type=int, default=640)
ap.add_argument("--batch", type=int, default=16)
ap.add_argument("--n-train", type=int, default=600)
ap.add_argument("--n-val", type=int, default=100)
ap.add_argument("--epochs", type=int, default=2)
ap.add_argument("--device", default="mps" if torch.backends.mps.is_available() else "cpu")
ap.add_argument("--workers", type=int, default=4)
a = ap.parse_args()
OUT = Path("step0")
OUT.mkdir(exist_ok=True)
MINI = Path("data/mini")
PLAN_IMAGES, PLAN_EPOCHS = 3000, 40               # planned training size: 15 trajectories x 100 frames x 2 views


def frames_to_yolo(i, split, n):
    folder = Path(a.raw) / f"{i:06d}"
    K = C.load_keypoints(folder / "keypoints_left.yaml")
    keep = set(np.linspace(1, len(K) - 1, min(n, len(K) - 1)).astype(int).tolist())
    (MINI / "images" / split).mkdir(parents=True, exist_ok=True)
    (MINI / "labels" / split).mkdir(parents=True, exist_ok=True)
    v, t, paths = cv2.VideoCapture(str(folder / "left_video.mp4")), 0, []
    while True:
        ok, img = v.read()
        if not ok or t >= len(K):
            break
        if t in keep:
            name = f"{i:06d}_L_{t:04d}"
            p = MINI / "images" / split / f"{name}.jpg"
            cv2.imwrite(str(p), cv2.resize(img, (960, 676), interpolation=cv2.INTER_AREA),
                        [cv2.IMWRITE_JPEG_QUALITY, 92])
            (MINI / "labels" / split / f"{name}.txt").write_text(C.yolo_label(K[t]))
            paths.append(p)
        t += 1
    v.release()
    return paths


def run_all(model, imgs, dev):
    """Wall-clock per image from numpy frame to keypoints back on the CPU (batch 1)."""
    ms, out = [], []
    for n, im in enumerate(imgs[:5] + imgs):       # 5 warm-up frames
        t = time.perf_counter()
        r = model.predict(im, imgsz=a.imgsz, device=dev, verbose=False, conf=0.25, max_det=4)[0]
        k, c = r.keypoints.data.cpu().numpy(), r.boxes.conf.cpu().numpy()
        if n >= 5:
            ms.append((time.perf_counter() - t) * 1e3)
            out.append((k, c))
    return np.array(ms), out


chip = platform.processor()
if platform.system() == "Darwin":
    chip = subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True, text=True).stdout.strip()
print(f"{chip} | macOS {platform.mac_ver()[0]} | torch {torch.__version__} | ultralytics {ultralytics.__version__} | {a.device}")

shutil.rmtree(MINI, ignore_errors=True)
ntr = len(frames_to_yolo(a.train_id, "train", a.n_train))
val = frames_to_yolo(a.val_id, "val", a.n_val)
C.write_data_yaml(MINI, MINI / "data.yaml")
print(f"mini set: {ntr} train, {len(val)} val images")

model, marks = YOLO(a.model), []
model.add_callback("on_train_start", lambda t: marks.append(time.time()))
model.add_callback("on_fit_epoch_end", lambda t: marks.append(time.time()))
model.train(data=str(MINI / "data.yaml"), epochs=a.epochs, imgsz=a.imgsz, batch=a.batch, device=a.device,
            workers=a.workers, fliplr=0.0, mosaic=0.0, seed=0, plots=False, val=True, patience=0,
            project=str(OUT.resolve()), name="compute_gate", exist_ok=True, verbose=False)
sec = np.diff(marks)[:a.epochs]
best = OUT / "compute_gate" / "weights" / "last.pt"

per_img = sec[-1] / (ntr + len(val) / 3)           # a validation image costs roughly a third of a training image
hours = per_img * PLAN_IMAGES * 1.1 * PLAN_EPOCHS / 3600

imgs = [cv2.imread(str(p)) for p in val]
res, preds = {}, {}
for dev in dict.fromkeys(["cpu", a.device]):
    ms, preds[dev] = run_all(YOLO(str(best)), imgs, dev)
    res[dev] = {"ms_median": round(float(np.median(ms)), 1), "ms_p95": round(float(np.percentile(ms, 95)), 1),
                "FPS": round(1000 / float(np.median(ms)), 1)}

agree = None
if a.device != "cpu":
    d, n_diff = [], 0
    for (k1, _), (k2, _) in zip(preds["cpu"], preds[a.device]):
        n_diff += len(k1) != len(k2)
        for p in k1:
            if len(k2):
                q = k2[np.argmin(np.linalg.norm(k2[..., :2] - p[None, :, :2], axis=-1).mean(1))]
                d.append(np.linalg.norm(p[:, :2] - q[:, :2], axis=-1).max())
    agree = {"instances_compared": len(d), "frames_with_different_count": n_diff,
             "max_keypoint_difference_px_median_p99": [round(float(np.percentile(d, q)), 3) for q in (50, 99)] if d else None}

rep = {"chip": chip, "macos": platform.mac_ver()[0], "torch": torch.__version__, "ultralytics": ultralytics.__version__,
       "model": a.model, "imgsz": a.imgsz, "batch": a.batch, "train_images": ntr, "val_images": len(val),
       "seconds_per_epoch": np.round(sec, 1).tolist(), "projected_hours_full_run": round(float(hours), 2),
       "inference_batch1": res, "device_agreement": agree}
(OUT / "compute_gate.json").write_text(json.dumps(rep, indent=1))
print("\n" + "=" * 24 + " REPORT (paste this) " + "=" * 24)
print(json.dumps(rep, indent=1))
print("\nGATES")
print(f"  full run ({PLAN_IMAGES} images x {PLAN_EPOCHS} epochs) <= 3 h: {'PASS' if hours <= 3 else 'FAIL'} ({hours:.1f} h)")
if agree:
    m = agree["max_keypoint_difference_px_median_p99"]
    if m is None:
        print("  MPS vs CPU agreement: not testable, no detections yet; rerun with --epochs 5")
    else:
        good = m[1] <= 1.0 and agree["frames_with_different_count"] <= 2
        print(f"  MPS vs CPU keypoints within 1 px (99th percentile): {'PASS' if good else 'FAIL'}")
if hours > 3:
    print("  Fallback order: --imgsz 512, then fewer frames per trajectory, then a frozen backbone.")
