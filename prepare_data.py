"""SV1 step 3a: stream SurgPose zip by zip; keep only what the later steps need.

train: every 10th frame, left + right view, as small JPGs; videos deleted.
dev:   every 10th frame, left view, as small JPGs; both videos kept (filter and stereo tuning).
test:  labels, calibration, kinematics and both videos kept. Nothing is computed on test here except completeness.
Safe to stop and rerun: finished trajectories are skipped, downloads resume.
"""
import argparse
import json
import shutil
from pathlib import Path

import cv2
import numpy as np

import sv1_common as C

ap = argparse.ArgumentParser()
ap.add_argument("--sets", nargs="+", choices=["train", "dev", "test"], default=["train", "dev", "test"])
ap.add_argument("--ids", type=int, nargs="+", help="only these trajectories")
ap.add_argument("--min-free-gb", type=float, default=8)
a = ap.parse_args()

RAW, ZIPS, YOLO, LAB = Path("data/raw"), Path("data/zips"), Path("data/yolo"), Path("data/labels")
IMG = (960, 676)
FRAMES = set(range(10, 1001, 10))
SETS = {"train": C.TRAIN_IDS, "dev": C.DEV_IDS, "test": C.TEST_IDS}
for d in (LAB, *(YOLO / k / s for k in ("images", "labels") for s in ("train", "val"))):
    d.mkdir(parents=True, exist_ok=True)


def write_images(i, folder, K, split, views):
    n = skipped = 0
    for s in views:
        v, t = cv2.VideoCapture(str(folder / f"{s}_video.mp4")), 0
        while True:
            if not v.grab():
                break
            if t in FRAMES and t < len(K[s]):
                k = K[s][t]
                if not np.isfinite(k).all():        # an unlabelled point would distort the box
                    skipped += 1
                else:
                    ok, img = v.retrieve()
                    if ok:
                        name = f"{i:06d}_{s[0].upper()}_{t:04d}"
                        cv2.imwrite(str(YOLO / "images" / split / f"{name}.jpg"),
                                    cv2.resize(img, IMG, interpolation=cv2.INTER_AREA), [cv2.IMWRITE_JPEG_QUALITY, 92])
                        (YOLO / "labels" / split / f"{name}.txt").write_text(C.yolo_label(k))
                        n += 1
            t += 1
        v.release()
    return n, skipped


def process(i, kind):
    flag = LAB / f"{i:06d}.json"
    if flag.exists():
        return json.loads(flag.read_text())
    folder = RAW / f"{i:06d}"
    if not (folder / ".complete.json").exists():
        free = shutil.disk_usage(".").free / 1e9
        if free < a.min_free_gb:
            raise SystemExit(f"Only {free:.1f} GB free on disk; free some space and rerun the same command.")
        z, _, _ = C.download_zip(i, ZIPS)
        folder, listing = C.extract_needed(z, i, RAW)
        (folder / ".complete.json").write_text(json.dumps({"contents": listing}))
        z.unlink()
    K = {s: C.load_keypoints(folder / f"keypoints_{s}.yaml") for s in ("left", "right")}
    np.savez_compressed(LAB / f"{i:06d}.npz", **K)
    r = {"id": i, "set": kind, "frames": [len(K["left"]), len(K["right"])], "missing": {}, "jump_px": {}}
    for s, k in K.items():
        frac = 1 - np.isfinite(k[..., 0]).mean(0)
        r["missing"][s] = {f"{arm}.{C.KPT_NAMES[j]}": round(float(frac[m, j]), 3)
                           for m, arm in enumerate(C.ARMS) for j in range(C.N_KPT) if frac[m, j] > 0}
        step = np.linalg.norm(np.diff(k, axis=0), axis=-1)
        r["jump_px"][s] = round(float(np.nanmax(step)), 1)
    f = K["left"][np.isfinite(K["left"])]
    r["whole_pixel_labels"] = bool(np.all(f == np.round(f)))
    cal = C.load_calib(folder / "StereoCalibrationDVRK.ini")
    n = min(r["frames"])
    _, dy = C.triangulate(K["left"][:n], K["right"][:n], cal, C.rectification(cal))
    r["row_error_px"] = round(float(np.nanmedian(np.abs(dy))), 2)
    r["images"], r["skipped"] = 0, 0
    if kind == "train":
        r["images"], r["skipped"] = write_images(i, folder, K, "train", ("left", "right"))
        for s in ("left", "right"):
            (folder / f"{s}_video.mp4").unlink(missing_ok=True)
    elif kind == "dev":
        r["images"], r["skipped"] = write_images(i, folder, K, "val", ("left",))
    flag.write_text(json.dumps(r))
    return r


rows = []
for kind in a.sets:
    for i in SETS[kind]:
        if a.ids and i not in a.ids:
            continue
        print(f"[{kind}] {i:06d} {C.TRAJ[i]}", flush=True)
        rows.append(process(i, kind))
C.write_data_yaml(YOLO, YOLO / "data.yaml")

print("\n" + "=" * 24 + " REPORT (paste this) " + "=" * 24)
print(f"{'id':<8}{'set':<7}{'frames':<13}{'images':>6}{'skipped':>9}{'row err':>9}{'max jump L/R':>15}  whole px  missing labels")
for r in rows:
    miss = "; ".join(f"{s}: " + ", ".join(f"{k} {v:.0%}" for k, v in m.items()) for s, m in r["missing"].items() if m)
    print(f"{r['id']:06d}  {r['set']:<7}{'/'.join(map(str, r['frames'])):<13}{r['images']:>6}{r['skipped']:>9}"
          f"{r['row_error_px']:>9}{str(r['jump_px']['left']) + '/' + str(r['jump_px']['right']):>15}"
          f"  {'yes' if r['whole_pixel_labels'] else 'no':<8}  {miss or '-'}")
bad = [f"{r['id']:06d}" for r in rows if r["row_error_px"] > 3]
print(f"images: train {len(list((YOLO / 'images/train').glob('*.jpg')))}, dev {len(list((YOLO / 'images/val').glob('*.jpg')))}")
print(f"stereo row error above 3 px: {bad or 'none'}")
print(f"disk free: {shutil.disk_usage('.').free / 1e9:.0f} GB")
