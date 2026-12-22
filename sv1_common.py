"""Shared SurgPose readers and geometry for SV1 (used by every step).

SurgPose: Wu et al., ICRA 2025; data Zenodo 15278516, CC BY 4.0.
Keypoints 1-5 = PSM1 (right instrument), 8-12 = PSM3 (left instrument).
Per instrument: shaft, wrist, jaw_base, tip_a, tip_b. Keypoints 6/7/13/14 exist
for a few frames only and are not used.
"""
import configparser
import re
import shutil
import time
import zipfile
from pathlib import Path

import cv2
import numpy as np
import yaml

W, H = 1400, 986
N_KPT = 5
KPT_NAMES = ["shaft", "wrist", "jaw_base", "tip_a", "tip_b"]
ARMS = {"PSM1": [1, 2, 3, 4, 5], "PSM3": [8, 9, 10, 11, 12]}
SKELETON = [(0, 1), (1, 2), (2, 3), (2, 4)]
OKS_SIGMA = 0.107            # same constant for all keypoints, fixed in the plan
RECORD = "15278516"

# instrument type per trajectory, from assets/stats.png in the authors' repo:
# id -> (PSM1, PSM3, background, lamp level)
_T = """0-5 LND LND gizzard 1.0
6-7 LND LND liver 1.0
8-9 MND Forceps liver 1.0
10-13 Forceps MND liver 1.0
14-16 Scissor MicroForceps gizzard 1.0
17-18 ProGrasp ProGrasp gizzard 1.0
19-19 ProGrasp ProGrasp liver 1.0
20-20 MicroForceps LND beef 0.5
21-21 LND Forceps beef 0.5
22-22 LND Forceps thigh 0.5
23-23 LND Scissor thigh 0.5
24-24 LND Scissor beef 0.5
25-25 MicroForceps LND thigh 0.5
26-26 MicroForceps LND beef 0.5
27-27 Forceps MND thigh 0.5
28-28 ProGrasp ProGrasp beef 0.5
29-29 ProGrasp ProGrasp thigh 0.5
30-30 LND LND thigh 1.0
31-31 LND LND beef 1.0
32-32 LND LND gizzard 1.0
33-33 LND LND liver 1.0"""
TRAJ = {}
for _l in _T.splitlines():
    _r, _a, _b, _bg, _lamp = _l.split()
    _lo, _hi = map(int, _r.split("-"))
    for _i in range(_lo, _hi + 1):
        TRAJ[_i] = (_a, _b, _bg, float(_lamp))

DEV_IDS = [5, 7, 13, 16, 18]                       # early stopping + all tuning
TRAIN_IDS = [i for i in range(20) if i not in DEV_IDS]
TEST_GROUPS = {"A_new_bg_half_light": list(range(20, 30)),
               "B_new_bg_full_light": [30, 31],
               "C_seen_bg_full_light": [32, 33]}
TEST_IDS = sum(TEST_GROUPS.values(), [])


# ------------------------------------------------------------------ download
def download_zip(i, dst, chunk=1 << 20):
    """Resumable download of one trajectory zip; returns (path, seconds, bytes fetched)."""
    import requests
    dst = Path(dst)
    dst.mkdir(parents=True, exist_ok=True)
    name = f"{i:06d}.zip"
    out, part = dst / name, dst / (name + ".part")
    if out.exists():
        return out, 0.0, 0
    url = f"https://zenodo.org/records/{RECORD}/files/{name}?download=1"
    t0, got = time.time(), 0
    for attempt in range(8):
        have = part.stat().st_size if part.exists() else 0
        try:
            with requests.get(url, stream=True, timeout=60,
                              headers={"Range": f"bytes={have}-"} if have else {}) as r:
                if r.status_code == 416:           # already complete
                    break
                if r.status_code == 429:
                    raise IOError("Zenodo rate limit (429)")
                r.raise_for_status()
                if have and r.status_code != 206:  # server ignored the range
                    have = 0
                total = have + int(r.headers.get("Content-Length", 0))
                with open(part, "ab" if have else "wb") as f:
                    for b in r.iter_content(chunk):
                        f.write(b)
                        have += len(b)
                        got += len(b)
                        dt = max(time.time() - t0, 1e-6)
                        print(f"\r  {name}: {have/1e6:7.1f} / {total/1e6:.1f} MB "
                              f"({got/1e6/dt:.1f} MB/s)", end="", flush=True)
            if total and have < total:
                raise IOError("connection closed early")
            break
        except Exception as e:
            print(f"\n  attempt {attempt + 1} stopped: {e}; retrying")
            time.sleep(10 * (attempt + 1))
    else:
        raise SystemExit(f"Could not download {name}. Run the same command again to resume.")
    print()
    if not zipfile.is_zipfile(part):
        raise SystemExit(f"{part} is not a valid zip; delete it and run again.")
    part.rename(out)
    return out, time.time() - t0, got


WANTED = {"keypoints_left.yaml", "keypoints_right.yaml", "bbox_left.json", "bbox_right.json",
          "api_cp_data.yaml", "api_jp_data.yaml", "StereoCalibrationDVRK.ini"}


def extract_needed(zip_path, i, raw_dir):
    """Copy labels, calibration, kinematics and the white-light videos; skip the UV ('green') videos."""
    out = Path(raw_dir) / f"{i:06d}"
    out.mkdir(parents=True, exist_ok=True)
    listing = []
    with zipfile.ZipFile(zip_path) as z:
        for m in z.infolist():
            if m.is_dir() or "__MACOSX" in m.filename:
                continue
            p = Path(m.filename)
            listing.append((m.filename, m.file_size))
            target = None
            if p.name in WANTED:
                target = p.name
            elif p.parent.name == "regular" and p.name in ("left_video.mp4", "right_video.mp4"):
                target = p.name
            if target:                              # fixed target names: no path traversal
                with z.open(m) as s, open(out / target, "wb") as d:
                    shutil.copyfileobj(s, d)
    return out, listing


# -------------------------------------------------------------------- labels
class _Loader(getattr(yaml, "CSafeLoader", yaml.SafeLoader)):
    """Safe loader that also accepts tuples."""


_Loader.add_constructor("tag:yaml.org,2002:python/tuple",
                        lambda l, n: tuple(l.construct_sequence(n, deep=True)))


def read_yaml(path):
    with open(path) as f:
        return yaml.load(f, Loader=_Loader)


def frame_entries(obj):
    """YAML root -> list ordered by frame index."""
    if isinstance(obj, dict):
        return [obj[k] for k in sorted(obj, key=lambda k: int(re.sub(r"\D", "", str(k)) or 0))]
    return list(obj)


def load_keypoints(path):
    """-> array (frames, 2 arms, 5 keypoints, 2), NaN where missing. Arm 0 = PSM1, 1 = PSM3."""
    fr = frame_entries(read_yaml(path))
    out = np.full((len(fr), 2, N_KPT, 2), np.nan)
    for t, d in enumerate(fr):
        if not d:
            continue
        d = {int(k): v for k, v in d.items()}
        for a, ids in enumerate(ARMS.values()):
            for j, kid in enumerate(ids):
                v = d.get(kid)
                if v is not None and len(v) >= 2 and v[0] is not None:
                    out[t, a, j] = (float(v[0]), float(v[1]))
    return out


def in_image(k):
    with np.errstate(invalid="ignore"):
        return (k[..., 0] >= 0) & (k[..., 0] < W) & (k[..., 1] >= 0) & (k[..., 1] < H)


def kpt_box(k, pad_frac=0.15, pad_min=40):
    """Padded keypoint box (x1, y1, x2, y2) clipped to the image; k = (5, 2) with NaN allowed."""
    ok = in_image(k)
    if ok.sum() < 3:
        return None
    lo, hi = k[ok].min(0), k[ok].max(0)
    pad = max(pad_min, pad_frac * float((hi - lo).max()))
    x1, y1 = np.maximum(lo - pad, 0)
    x2, y2 = np.minimum(hi + pad, [W - 1, H - 1])
    return np.array([x1, y1, x2, y2])


def yolo_label(kpts):
    """YOLO-pose text for one frame; kpts (2 arms, 5, 2). One class: the arm is NOT given to the network."""
    rows = []
    for k in kpts:
        b = kpt_box(k)
        if b is None:
            continue
        r = [0, (b[0] + b[2]) / 2 / W, (b[1] + b[3]) / 2 / H, (b[2] - b[0]) / W, (b[3] - b[1]) / H]
        for p, ok in zip(k, in_image(k)):
            r += [p[0] / W, p[1] / H, 2] if ok else [0, 0, 0]
        rows.append(" ".join(f"{v:.6f}" if n else "0" for n, v in enumerate(r)))
    return "\n".join(rows) + ("\n" if rows else "")


def write_data_yaml(root, path):
    d = {"path": str(Path(root).resolve()), "train": "images/train", "val": "images/val",
         "names": {0: "instrument"}, "kpt_shape": [N_KPT, 3], "flip_idx": list(range(N_KPT)),
         "kpt_oks_sigmas": [OKS_SIGMA] * N_KPT}
    with open(path, "w") as f:
        yaml.safe_dump(d, f, sort_keys=False)


def shrink(img, mode="area960"):
    """Downscale a frame for the detector. area960: as in training. fast: half size by area, then linear to 512."""
    if mode == "area960":
        return cv2.resize(img, (960, 676), interpolation=cv2.INTER_AREA)
    half = cv2.resize(img, (W // 2, H // 2), interpolation=cv2.INTER_AREA)
    return cv2.resize(half, (512, 361), interpolation=cv2.INTER_LINEAR)


# -------------------------------------------------------------------- stereo
def load_calib(path):
    c = configparser.ConfigParser()
    c.read(path)
    L, R = c["StereoLeft"], c["StereoRight"]

    def K(s):
        return np.array([[float(s["fc_x"]), 0, float(s["cc_x"])],
                         [0, float(s["fc_y"]), float(s["cc_y"])], [0, 0, 1.0]])

    def D(s):
        return np.array([float(s.get(f"kc_{i}", 0)) for i in range(8)])

    return {"K1": K(L), "D1": D(L), "K2": K(R), "D2": D(R),
            "R": np.array([float(R[f"R_{i}"]) for i in range(9)]).reshape(3, 3),
            "T": np.array([float(R[f"T_{i}"]) for i in range(3)]),
            "size": (int(round(float(L["res_x"]))), int(round(float(L["res_y"]))))}


def rectification(cal, transpose_R=False):
    R = cal["R"].T if transpose_R else cal["R"]
    R1, R2, P1, P2, Q, _, _ = cv2.stereoRectify(cal["K1"], cal["D1"], cal["K2"], cal["D2"],
                                                cal["size"], R, cal["T"].reshape(3, 1), alpha=0)
    return {"R1": R1, "R2": R2, "P1": P1, "P2": P2, "Q": Q}


def rectify_points(pts, cal, rec, side):
    n = "1" if side == "left" else "2"
    p = np.asarray(pts, float).reshape(-1, 1, 2)
    out = np.full((len(p), 2), np.nan)
    ok = np.isfinite(p).all((1, 2))
    if ok.any():
        out[ok] = cv2.undistortPoints(p[ok], cal["K" + n], cal["D" + n], R=rec["R" + n],
                                      P=rec["P" + n]).reshape(-1, 2)
    return out.reshape(np.shape(pts))


def triangulate(left, right, cal, rec):
    """Raw-pixel left/right points (..., 2) -> 3D in the rectified left frame (calibration units), dy in px."""
    l, r = rectify_points(left, cal, rec, "left"), rectify_points(right, cal, rec, "right")
    P1, P2 = rec["P1"], rec["P2"]
    f, fB = P1[0, 0], -P2[0, 3]                     # P2[0,3] = Tx * f
    disp = (l[..., 0] - P1[0, 2]) - (r[..., 0] - P2[0, 2])
    with np.errstate(divide="ignore", invalid="ignore"):
        Z = fB / disp
    X = (l[..., 0] - P1[0, 2]) * Z / f
    Y = ((l[..., 1] + r[..., 1]) / 2 - P1[1, 2]) * Z / f
    return np.stack([X, Y, Z], -1), l[..., 1] - r[..., 1]
