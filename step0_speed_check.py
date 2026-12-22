"""SV1 step 0c: why was training so slow? Short timing runs, each in a fresh process with a time cap.

Needs data/mini (made by step0_compute_gate.py). Takes about 5-15 minutes. No accuracy is measured.
"""
import argparse
import json
import os
import platform
import subprocess
import sys
import time
from pathlib import Path

CAP = 100          # seconds of batches per training run
MAX_BATCHES = 15
SKIP = 3           # warm-up batches ignored
PLAN_IMAGES, PLAN_EPOCHS = 3000, 40
MB = 1e6

BASE = dict(model="yolo26n-pose.pt", imgsz=640, batch=16, amp=True, deterministic=True, freeze=None)
RUNS = {
    "network_only":        dict(kind="net"),
    "as_before":           dict(kind="train"),
    "not_deterministic":   dict(kind="train", deterministic=False),
    "no_amp":              dict(kind="train", deterministic=False, amp=False),
    "batch_8":             dict(kind="train", deterministic=False, batch=8),
    "size_512":            dict(kind="train", deterministic=False, imgsz=512),
    "frozen_backbone":     dict(kind="train", deterministic=False, freeze=10),
    "yolo11n":             dict(kind="train", deterministic=False, model="yolo11n-pose.pt"),
    "inference":           dict(kind="infer"),
}


def med(x):
    x = sorted(x)
    return x[len(x) // 2] if x else None


def child(name, dev):
    import torch
    from ultralytics import YOLO
    c = {**BASE, **RUNS[name]}
    out = {}
    sync = torch.mps.synchronize if dev == "mps" else (lambda: None)

    def mem():
        return round(torch.mps.driver_allocated_memory() / MB) if dev == "mps" else None

    if c["kind"] == "net":                                  # forward + backward, no loss code, no data loading
        m = YOLO(c["model"]).model.to(dev).train()
        for p in m.parameters():
            p.requires_grad_(True)
        x, ts = torch.rand(c["batch"], 3, c["imgsz"], c["imgsz"], device=dev), []

        def total(o):
            if torch.is_tensor(o):
                return o.float().mean() if o.is_floating_point() and o.requires_grad else 0.0
            if isinstance(o, dict):
                return sum(total(v) for v in o.values())
            return sum(total(v) for v in o) if isinstance(o, (list, tuple)) else 0.0

        t_start = time.perf_counter()
        while len(ts) < MAX_BATCHES and time.perf_counter() - t_start < CAP:
            t = time.perf_counter()
            total(m(x)).backward()
            m.zero_grad(set_to_none=True)
            sync()
            ts.append(time.perf_counter() - t)
        out = {"s_per_batch": ts, "batch": c["batch"], "gpu_MB": mem()}

    elif c["kind"] == "train":
        class Stop(Exception):
            pass

        marks = []

        def tick(_):
            sync()
            marks.append(time.perf_counter())
            if len(marks) > MAX_BATCHES or marks[-1] - marks[0] > CAP:
                raise Stop

        m = YOLO(c["model"])
        m.add_callback("on_train_epoch_start", lambda t: marks.append(time.perf_counter()) if not marks else None)
        m.add_callback("on_train_batch_end", tick)
        try:
            m.train(data="data/mini/data.yaml", epochs=2, imgsz=c["imgsz"], batch=c["batch"], device=dev, workers=0,
                    amp=c["amp"], deterministic=c["deterministic"], freeze=c["freeze"], fliplr=0.0, mosaic=0.0,
                    seed=0, plots=False, val=False, verbose=False, project=str(Path("step0").resolve()),
                    name="speed_check", exist_ok=True)
        except Stop:
            pass
        out = {"s_per_batch": [b - a for a, b in zip(marks, marks[1:])], "batch": c["batch"], "gpu_MB": mem()}

    else:                                                   # batch 1, fresh process, CPU vs GPU
        import cv2
        import numpy as np
        w = Path("step0/compute_gate/weights/last.pt")
        w = str(w) if w.exists() else c["model"]
        imgs = [cv2.imread(str(p)) for p in sorted(Path("data/mini/images/val").glob("*.jpg"))[:30]]
        x = torch.stack([torch.from_numpy(cv2.resize(i, (640, 448))[..., ::-1].copy()).permute(2, 0, 1)
                         for i in imgs[:8]]).float() / 255
        raw = {}
        for d in dict.fromkeys(["cpu", dev]):
            net = YOLO(w).model.fuse().eval().to(d)
            xs, ts = x.to(d), []
            with torch.inference_mode():
                for n in range(40):
                    t = time.perf_counter()
                    y = net(xs[n % 8:n % 8 + 1])
                    y = y[0] if isinstance(y, (tuple, list)) else y
                    y = y.cpu()
                    ts.append((time.perf_counter() - t) * 1e3)
                one = net(xs[:1])
                raw[d] = (one[1] if isinstance(one, (tuple, list)) else one)
            pm, ts2 = YOLO(w), []
            for im in imgs[:3] + imgs:
                t = time.perf_counter()
                r = pm.predict(im, imgsz=640, device=d, verbose=False, max_det=4)[0]
                r.keypoints.data.cpu()
                ts2.append((time.perf_counter() - t) * 1e3)
            out[d] = {"network_ms": round(med(ts[8:]), 1), "full_predict_ms": round(med(ts2[3:]), 1),
                      "device_really_used": str(next(pm.predictor.model.parameters()).device)
                      if hasattr(pm.predictor.model, "parameters") and list(pm.predictor.model.parameters())
                      else str(pm.predictor.device)}

        def flat(o):                                        # raw box/keypoint tensors before any selection
            if torch.is_tensor(o):
                return [o.detach().float().cpu()]
            if isinstance(o, dict):
                return [t for k in sorted(o) for t in flat(o[k])]
            return [t for v in o for t in flat(v)] if isinstance(o, (list, tuple)) else []

        if len(raw) == 2:
            p, q = (flat(v) for v in raw.values())
            out["raw_output_max_abs_difference"] = max(
                (float((s - t).abs().max()) for s, t in zip(p, q) if s.shape == t.shape), default=None)
    print("RESULT " + json.dumps(out), flush=True)


def shell(*cmd):
    try:
        return subprocess.run(cmd, capture_output=True, text=True, timeout=15).stdout.strip()
    except Exception:
        return ""


def snapshot():
    import psutil
    v, s = psutil.virtual_memory(), psutil.swap_memory()
    return {"free_RAM_GB": round(v.available / 1e9, 1), "swap_used_GB": round(s.used / 1e9, 1)}


def system_report():
    import psutil
    ps = list(psutil.process_iter(["pid", "name", "memory_info"]))
    for p in ps:
        try:
            p.cpu_percent()
        except psutil.Error:
            pass
    time.sleep(2)
    rows = []
    for p in ps:
        try:
            if p.pid != os.getpid():
                rows.append((p.cpu_percent(), (p.info["memory_info"].rss if p.info["memory_info"] else 0) / 1e9,
                             p.info["name"]))
        except psutil.Error:
            pass
    print(f"  RAM {psutil.virtual_memory().total / 1e9:.0f} GB, now {snapshot()}, "
          f"load {os.getloadavg()[0]:.1f} on {os.cpu_count()} cores")
    if platform.system() == "Darwin":
        batt, low = shell("pmset", "-g", "batt").splitlines(), shell("pmset", "-g")
        low = [l.split()[-1] for l in low.splitlines() if "lowpowermode" in l]
        print(f"  power: {batt[0] if batt else '?'}; low power mode: {low[0] if low else '?'}")
    print("  busiest by CPU:   ", ", ".join(f"{n} {c:.0f}%" for c, _, n in sorted(rows, reverse=True)[:5]))
    print("  biggest by memory:", ", ".join(f"{n} {m:.1f} GB" for _, m, n in sorted(rows, key=lambda r: -r[1])[:5]))


def main():
    import torch
    dev = "mps" if torch.backends.mps.is_available() else "cpu"
    if not Path("data/mini/data.yaml").exists():
        raise SystemExit("data/mini is missing: run step0_compute_gate.py first.")
    print("\nSYSTEM BEFORE")
    system_report()
    res = {}
    for name, cfg in RUNS.items():
        print(f"\nrunning {name} ...", flush=True)
        before = snapshot()
        try:
            p = subprocess.run([sys.executable, __file__, "--child", name, "--device", dev],
                               capture_output=True, text=True, timeout=CAP * 3)
            line = [l for l in p.stdout.splitlines() if l.startswith("RESULT ")]
            r = json.loads(line[-1][7:]) if line else {"error": (p.stderr or p.stdout)[-400:]}
        except subprocess.TimeoutExpired:
            r = {"error": f"no result after {CAP * 3} s"}
        r["swap_change_GB"] = round(snapshot()["swap_used_GB"] - before["swap_used_GB"], 1)
        res[name] = r
        print("  ", str(r)[:300])
    Path("step0").mkdir(exist_ok=True)
    Path("step0/speed_check.json").write_text(json.dumps(res, indent=1))

    print("\n" + "=" * 24 + " REPORT (paste this) " + "=" * 24)
    print(f"torch {torch.__version__} | {dev}")
    print("SYSTEM AFTER")
    system_report()
    print(f"\n{'run':<20}{'s/batch':>9}{'last/first':>12}{'ms/image':>10}{'hours*':>8}{'GPU MB':>8}{'swap GB':>9}")
    for name, r in res.items():
        t = r.get("s_per_batch", [])[SKIP:]
        if len(t) < 2:
            if name != "inference":
                print(f"{name:<20} {r.get('error') or 'too slow: ' + str(r.get('s_per_batch'))}")
            continue
        s, h = med(t), len(t) // 2
        hrs = s / r["batch"] * PLAN_IMAGES * PLAN_EPOCHS / 3600
        print(f"{name:<20}{s:>9.2f}{med(t[h:]) / med(t[:h]):>12.2f}{1e3 * s / r['batch']:>10.0f}{hrs:>8.1f}"
              f"{str(r['gpu_MB']):>8}{r['swap_change_GB']:>9}")
    print(f"* training only, {PLAN_IMAGES} images x {PLAN_EPOCHS} epochs, no validation")
    print("inference (batch 1):", json.dumps(res["inference"], indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--child")
    ap.add_argument("--device", default="cpu")
    a = ap.parse_args()
    child(a.child, a.device) if a.child else main()
