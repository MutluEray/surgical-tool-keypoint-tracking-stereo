"""SV1 step 0a: download two SurgPose trajectories, check labels, video, calibration and kinematics.

Writes step0/data_gate.json and overlay images. Paste the printed REPORT back.
"""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np

import sv1_common as C

ap = argparse.ArgumentParser()
ap.add_argument("--ids", type=int, nargs="+", default=[0, 23])
ap.add_argument("--raw", default="data/raw")
ap.add_argument("--zips", default="data/zips")
ap.add_argument("--keep-zips", action="store_true")
a = ap.parse_args()
OUT = Path("step0")
OUT.mkdir(exist_ok=True)


def describe(o, depth=0, key=""):
    """Short outline of an unknown YAML structure."""
    pad = "    " + "  " * depth
    if isinstance(o, dict):
        ks = list(o)
        lines = [f"{pad}{key}dict, {len(ks)} keys: {[str(k) for k in ks[:6]]}"]
        return lines + (describe(o[ks[0]], depth + 1, f"[{ks[0]}] ") if ks and depth < 5 else [])
    if isinstance(o, (list, tuple)):
        lines = [f"{pad}{key}list, length {len(o)}"]
        if o and isinstance(o[0], (dict, list, tuple)) and depth < 5:
            return lines + describe(o[0], depth + 1, "[0] ")
        return [lines[0] + f": {str(list(o[:6]))[:160]}"]
    return [f"{pad}{key}{type(o).__name__}: {str(o)[:120]}"]


def video_info(p):
    v = cv2.VideoCapture(str(p))
    fps, n, w, h = (v.get(x) for x in (cv2.CAP_PROP_FPS, cv2.CAP_PROP_FRAME_COUNT,
                                       cv2.CAP_PROP_FRAME_WIDTH, cv2.CAP_PROP_FRAME_HEIGHT))
    dec = 0
    while v.grab():
        dec += 1
    v.release()
    return {"fps": round(fps, 3), "frames_header": int(n), "frames_decoded": dec,
            "size": [int(w), int(h)], "MB": round(p.stat().st_size / 1e6, 1)}


def pct(x, q):
    x = np.asarray(x)[np.isfinite(x)]
    return round(float(np.percentile(x, q)), 3) if x.size else None


report = {}
for i in a.ids:
    print(f"\n=== {i:06d} {C.TRAJ[i]} ===")
    folder = Path(a.raw) / f"{i:06d}"
    done = folder / ".complete.json"
    if done.exists():
        meta = json.loads(done.read_text())
        print("  already extracted")
    else:
        z, sec, got = C.download_zip(i, a.zips)
        folder, listing = C.extract_needed(z, i, a.raw)
        meta = {"zip_MB": round(z.stat().st_size / 1e6, 1), "MB_per_s": round(got / 1e6 / sec, 2) if sec else None,
                "contents": [[n, round(s / 1e6, 2)] for n, s in listing]}
        done.write_text(json.dumps(meta))
        if not a.keep_zips:
            z.unlink()
    r = {"zip_MB": meta["zip_MB"], "MB_per_s": meta["MB_per_s"], "contents_MB": meta["contents"]}
    missing = [n for n in sorted(C.WANTED | {"left_video.mp4", "right_video.mp4"}) if not (folder / n).exists()]
    r["missing_files"] = missing
    r["video"] = {s: video_info(folder / f"{s}_video.mp4") for s in ("left", "right")
                  if (folder / f"{s}_video.mp4").exists()}

    # labels
    K = {s: C.load_keypoints(folder / f"keypoints_{s}.yaml") for s in ("left", "right")}
    lab = {}
    for s, k in K.items():
        vis = C.in_image(k)
        motion = np.linalg.norm(np.diff(k, axis=0), axis=-1)
        acc = np.linalg.norm(np.diff(k, n=2, axis=0), axis=-1)
        cx = np.nanmean(k[..., 0], axis=2)
        boxes = [[C.kpt_box(k[t, m]) for m in range(2)] for t in range(len(k))]
        overlap = sum(1 for b in boxes if b[0] is not None and b[1] is not None
                      and min(b[0][2], b[1][2]) > max(b[0][0], b[1][0])
                      and min(b[0][3], b[1][3]) > max(b[0][1], b[1][1]))
        lab[s] = {"frames": len(k),
                  "labelled_fraction_PSM1": np.round(np.isfinite(k[:, 0, :, 0]).mean(0), 4).tolist(),
                  "labelled_fraction_PSM3": np.round(np.isfinite(k[:, 1, :, 0]).mean(0), 4).tolist(),
                  "outside_image_fraction": round(float((np.isfinite(k[..., 0]) & ~vis).mean()), 4),
                  "motion_px_per_frame_median_p95_max": [pct(motion, 50), pct(motion, 95), pct(motion, 100)],
                  "label_2nd_difference_px_median_p95_max": [pct(acc, 50), pct(acc, 95), pct(acc, 100)],
                  "frames_PSM1_left_of_PSM3": int((cx[:, 0] < cx[:, 1]).sum()),
                  "frames_boxes_overlap": overlap}
    r["labels"] = lab

    # authors' boxes
    bb = {}
    for s in ("left", "right"):
        p = folder / f"bbox_{s}.json"
        if p.exists():
            d = json.loads(p.read_text())
            first = d[next(iter(d))]
            bb[s] = {"frames": len(d), "keys": list(first)[:4],
                     "none_boxes": sum(v is None for f in d.values() for v in (f or {}).values())}
    r["author_boxes"] = bb

    # stereo: triangulate the left and right labels; the right R convention gives the smaller row error
    cal = C.load_calib(folder / "StereoCalibrationDVRK.ini")
    st = {"calib_size": cal["size"], "f_px": round(cal["K1"][0, 0], 1), "T": np.round(cal["T"], 4).tolist()}
    n = min(len(K["left"]), len(K["right"]))
    for name, tr in (("R_as_stored", False), ("R_transposed", True)):
        try:
            rec = C.rectification(cal, tr)
            X, dy = C.triangulate(K["left"][:n], K["right"][:n], cal, rec)
            Z = X[..., 2]
            fB = -rec["P2"][0, 3]
            st[name] = {"abs_row_error_px_median_p95": [pct(np.abs(dy), 50), pct(np.abs(dy), 95)],
                        "depth_median_p5_p95": [pct(Z, 50), pct(Z, 5), pct(Z, 95)],
                        "depth_change_per_px_disparity": round(float(np.nanmedian(Z) ** 2 / abs(fB)), 3),
                        "shaft_wrist_length_median_iqr": [
                            pct(np.linalg.norm(X[:, :, 0] - X[:, :, 1], axis=-1), q) for q in (50, 25, 75)],
                        "wrist_jaw_length_median_iqr": [
                            pct(np.linalg.norm(X[:, :, 1] - X[:, :, 2], axis=-1), q) for q in (50, 25, 75)]}
        except cv2.error as e:
            st[name] = f"failed: {str(e)[:120]}"
    r["stereo"] = st

    r["kinematics_outline"] = {}
    for f in ("api_cp_data.yaml", "api_jp_data.yaml"):
        if (folder / f).exists():
            try:
                r["kinematics_outline"][f] = describe(C.read_yaml(folder / f))
            except Exception as e:
                r["kinematics_outline"][f] = [f"    could not parse: {str(e)[:200]}"]

    # overlays: are labels on the white-light frames, and in the right frame?
    for s in ("left", "right"):
        v = cv2.VideoCapture(str(folder / f"{s}_video.mp4"))
        want, tiles, t = [1, 300, 600, 900], [], 0
        while len(tiles) < len(want):
            ok, img = v.read()
            if not ok:
                break
            if t in want and t < len(K[s]):
                for m, col in enumerate([(0, 255, 255), (255, 255, 0)]):
                    k = K[s][t, m]
                    for p, q in C.SKELETON:
                        if np.isfinite(k[[p, q]]).all():
                            cv2.line(img, tuple(int(c) for c in k[p]), tuple(int(c) for c in k[q]), col, 2)
                    for j in range(C.N_KPT):
                        if np.isfinite(k[j]).all():
                            c = tuple(int(c) for c in k[j])
                            cv2.circle(img, c, 6, col, 2)
                            cv2.putText(img, str(j + 1), (c[0] + 8, c[1] - 8), 0, 0.8, col, 2)
                cv2.putText(img, f"{i:06d} {s} frame {t}", (20, 40), 0, 1.1, (255, 255, 255), 2)
                tiles.append(cv2.resize(img, (C.W // 2, C.H // 2)))
            t += 1
        v.release()
        if len(tiles) == 4:
            cv2.imwrite(str(OUT / f"overlay_{i:06d}_{s}.jpg"),
                        np.vstack([np.hstack(tiles[:2]), np.hstack(tiles[2:])]))
    report[f"{i:06d}"] = r

(OUT / "data_gate.json").write_text(json.dumps(report, indent=1))

print("\n" + "=" * 24 + " REPORT (paste this) " + "=" * 24)
for k, r in report.items():
    print(f"\n[{k}] zip {r['zip_MB']} MB at {r['MB_per_s']} MB/s, missing files: {r['missing_files'] or 'none'}")
    for n, mb in r["contents_MB"]:
        print(f"    {mb:9.2f} MB  {n}")
    for s, v in r["video"].items():
        print(f"  video {s}: {v}")
    for s, v in r["labels"].items():
        print(f"  labels {s}:")
        for q, w in v.items():
            print(f"    {q}: {w}")
    print(f"  author boxes: {r['author_boxes']}")
    print("  stereo:")
    for q, w in r["stereo"].items():
        print(f"    {q}: {w}")
    for f, lines in r["kinematics_outline"].items():
        print(f"  {f}")
        print("\n".join(lines))

ok_lab = all(min(v["labelled_fraction_PSM1"] + v["labelled_fraction_PSM3"]) >= 0.95
             for r in report.values() for v in r["labels"].values())
ok_sync = all(abs(v["frames_decoded"] - r["labels"][s]["frames"]) <= 1
              for r in report.values() for s, v in r["video"].items())
row = [min((r["stereo"][c]["abs_row_error_px_median_p95"][0] for c in ("R_as_stored", "R_transposed")
            if isinstance(r["stereo"][c], dict) and r["stereo"][c]["abs_row_error_px_median_p95"][0] is not None),
           default=np.inf) for r in report.values()]
ok_st = max(row) <= 3.0
rates = [r["MB_per_s"] for r in report.values() if r["MB_per_s"]]
print("\nGATES")
print(f"  labels >= 95% complete, both views, both trajectories: {'PASS' if ok_lab else 'FAIL'}")
print(f"  video frames = label frames (+-1):                     {'PASS' if ok_sync else 'FAIL'}")
print(f"  stereo row error <= 3 px median (best R convention):   {'PASS' if ok_st else 'FAIL'}  {np.round(row, 2)}")
if rates:
    print(f"  all 34 zips (23.1 GB) at the measured speed:           {23100 / np.mean(rates) / 3600:.1f} h")
print("  Also look at step0/overlay_*.jpg: are the dots on the instruments?")
