"""SV1 step 3b: train YOLO26n-pose on the SurgPose training trajectories; stop on the dev trajectories.

Stops early on: stall (10 epochs without a better dev pose mAP50-95), stuck (mAP50 < 0.05 after 8 epochs),
success (mAP50-95 >= 0.95; off with --no-success-stop), 3 h wall time, or batches far slower than the measured normal speed.
The kept model is the best epoch by dev POSE mAP50-95 (Ultralytics' own best.pt mixes in the box score).
"""
import argparse
import json
import shutil
import time
from pathlib import Path

import psutil
import torch
from ultralytics import YOLO

ap = argparse.ArgumentParser()
ap.add_argument("--model", default="yolo26n-pose.pt")
ap.add_argument("--imgsz", type=int, default=512)
ap.add_argument("--batch", type=int, default=16)
ap.add_argument("--epochs", type=int, default=40)
ap.add_argument("--patience", type=int, default=10)
ap.add_argument("--max-hours", type=float, default=3.0)
ap.add_argument("--max-batch-seconds", type=float, default=3.0, help="stop if batches are this slow (normal: about 1 s)")
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--name", default="pose26n_512")
ap.add_argument("--resume", action="store_true")
ap.add_argument("--no-success-stop", action="store_true", help="ignore the 0.95 target; stop on stall, stuck, epochs or time")
a = ap.parse_args()

dev = "mps" if torch.backends.mps.is_available() else "cpu"
run = Path("runs") / a.name
keep, log = run / "best_pose.pt", run / "history.json"
hist = json.loads(log.read_text()) if a.resume and log.exists() else []
if not a.resume and (run / "weights/last.pt").exists():
    raise SystemExit(f"{run} already exists. Add --resume to continue it, or --name something_else to start again.")

if a.resume and (run / "finished.txt").exists():
    raise SystemExit(f"{run} is already finished; best model: {keep}")

v, s = psutil.virtual_memory(), psutil.swap_memory()
print(f"device {dev} | free RAM {v.available / 1e9:.1f} GB | swap used {s.used / 1e9:.1f} GB")
if v.available < 6e9:
    print("WARNING: less than 6 GB of RAM is free. Close other Python jobs, Chrome and VS Code, or training may crawl.")

t0 = time.time() - sum(h["seconds"] for h in hist)
state = {"epoch_start": time.time(), "ticks": [], "why": "all planned epochs done"}


def epoch_start(t):
    state["epoch_start"], state["ticks"] = time.time(), []


def batch_end(t):
    k = state["ticks"]
    k.append(time.time())
    if len(k) >= 31:
        d = sorted(y - x for x, y in zip(k[-31:], k[-30:]))
        if d[15] > a.max_batch_seconds:
            raise SystemExit(f"\nSTOPPED: batches take {d[15]:.1f} s, normal is about 1 s. The Mac is probably out of memory. "
                             f"Close other apps, then run the same command"
                             f"{' with --resume' if hist else ' (delete ' + str(run) + ' first)'}.")


def epoch_end(t):
    if not state["ticks"]:                          # Ultralytics fires this once more after training
        return
    state["ticks"], ep = [], t.epoch + 1
    m = {k: float(t.metrics.get(f"metrics/{k}(P)", 0)) for k in ("mAP50", "mAP50-95")}
    best = max((h["mAP50-95"] for h in hist), default=-1)
    hist.append({"epoch": ep, **m, "box_mAP50-95": float(t.metrics.get("metrics/mAP50-95(B)", 0)),
                 "seconds": round(time.time() - state["epoch_start"], 1)})
    if m["mAP50-95"] > best:
        shutil.copy(t.last, keep)
    log.write_text(json.dumps(hist, indent=1))
    b = max(hist, key=lambda h: h["mAP50-95"])
    used = time.time() - t0
    print(f"  dev pose mAP50 {m['mAP50']:.3f}, mAP50-95 {m['mAP50-95']:.3f} (best {b['mAP50-95']:.3f} at epoch {b['epoch']}), "
          f"{hist[-1]['seconds']:.0f} s, {used / 3600:.2f} h so far", flush=True)
    why = None
    if m["mAP50-95"] >= 0.95 and not a.no_success_stop:
        why = "success: mAP50-95 >= 0.95"
    elif ep >= 8 and b["mAP50"] < 0.05 and max(h["mAP50"] for h in hist) < 0.05:
        why = "stuck: mAP50 < 0.05 after 8 epochs"
    elif ep - b["epoch"] >= a.patience:
        why = f"stall: no better epoch in {a.patience}"
    elif used + hist[-1]["seconds"] > a.max_hours * 3600:
        why = f"time limit {a.max_hours} h"
    if why:
        state["why"], t.stop = why, True


model = YOLO(str(run / "weights/last.pt") if a.resume else a.model)
for ev, fn in (("on_train_epoch_start", epoch_start), ("on_train_batch_end", batch_end), ("on_fit_epoch_end", epoch_end)):
    model.add_callback(ev, fn)
if a.resume:
    model.train(resume=True)
else:
    model.train(data="data/yolo/data.yaml", epochs=a.epochs, imgsz=a.imgsz, batch=a.batch, device=dev, workers=0,
                patience=0, seed=a.seed, mosaic=0.0, fliplr=0.0, max_det=10, plots=False,
                project=str(Path("runs").resolve()), name=a.name, exist_ok=True)

(run / "finished.txt").write_text(state["why"])
b = max(hist, key=lambda h: h["mAP50-95"])
print("\n" + "=" * 24 + " REPORT (paste this) " + "=" * 24)
print(f"{a.model}, {a.imgsz} px, seed {a.seed}, {dev}, torch {torch.__version__}")
print(f"stopped: {state['why']}; {len(hist)} epochs, {sum(h['seconds'] for h in hist) / 3600:.2f} h")
print(f"best epoch {b['epoch']}: dev pose mAP50 {b['mAP50']:.3f}, mAP50-95 {b['mAP50-95']:.3f}, box mAP50-95 {b['box_mAP50-95']:.3f}")
print("epoch: pose mAP50-95 | " + "  ".join(f"{h['epoch']}:{h['mAP50-95']:.3f}" for h in hist))
print("seconds per epoch    | " + "  ".join(f"{h['seconds']:.0f}" for h in hist))
print(f"model kept: {keep}")
if b["mAP50-95"] < 0.60:
    print("Dev mAP50-95 is below 0.60: the plan allows one try with yolo26s-pose if it fits in 3 h.")
