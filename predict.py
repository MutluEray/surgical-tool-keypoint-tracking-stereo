"""SV1 step 4a: run the trained model on every video frame and store the detections (nothing is scored here).

Output data/pred/<id>.npz: for left and right, up to 4 detections per frame, keypoints in original 1400 x 986 pixels.
"""
import argparse
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from ultralytics import YOLO

import sv1_common as C

ap = argparse.ArgumentParser()
ap.add_argument("--set", choices=["dev", "test"], required=True)
ap.add_argument("--weights", default="runs/pose26n_512_full/best_pose.pt")
ap.add_argument("--imgsz", type=int, default=512)
ap.add_argument("--batch", type=int, default=16)
ap.add_argument("--resize", choices=["area960", "fast"], default="area960")
ap.add_argument("--out", default="data/pred_full")
a = ap.parse_args()
dev = "mps" if torch.backends.mps.is_available() else "cpu"
OUT, M = Path(a.out), 4
IMG = (960, 676) if a.resize == "area960" else (512, 361)
OUT.mkdir(parents=True, exist_ok=True)
model = YOLO(a.weights)


def run_video(path):
    if not path.exists():
        raise SystemExit(f"{path} is missing: run prepare_data.py --sets {a.set} first.")
    v, buf, conf, kpt = cv2.VideoCapture(str(path)), [], [], []

    def flush():
        for r in model.predict(buf, imgsz=a.imgsz, device=dev, conf=0.05, max_det=M, verbose=False):
            c, k = np.full(M, np.nan), np.full((M, C.N_KPT, 3), np.nan)
            n = min(len(r.boxes), M)
            if n:
                c[:n] = r.boxes.conf.cpu().numpy()[:n]
                k[:n] = r.keypoints.data.cpu().numpy()[:n]
                k[:n, :, 0] *= C.W / IMG[0]
                k[:n, :, 1] *= C.H / IMG[1]
            conf.append(c)
            kpt.append(k)
        buf.clear()

    while True:
        ok, img = v.read()
        if not ok:
            break
        buf.append(C.shrink(img, a.resize))
        if len(buf) == a.batch:
            flush()
    if buf:
        flush()
    v.release()
    return np.array(conf), np.array(kpt)


t0 = time.time()
for i in (C.DEV_IDS if a.set == "dev" else C.TEST_IDS):
    f = OUT / f"{i:06d}.npz"
    if f.exists():
        print(f"{i:06d} already done")
        continue
    d = {}
    for s in ("left", "right"):
        d[f"{s}_conf"], d[f"{s}_kpt"] = run_video(Path("data/raw") / f"{i:06d}" / f"{s}_video.mp4")
    np.savez_compressed(f, **d)
    n = [(np.nan_to_num(d[f"{s}_conf"]) >= 0.25).sum(1) for s in ("left", "right")]
    print(f"{i:06d}: {len(n[0])} frames, exactly two instruments found in {np.mean(n[0] == 2):.1%} left / "
          f"{np.mean(n[1] == 2):.1%} right, {(time.time() - t0) / 60:.1f} min", flush=True)
