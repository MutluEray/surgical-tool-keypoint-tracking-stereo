"""SV1 step 6b: project video (H.264 mp4): tracked keypoints on three test videos, plus a clean close-up of each tool."""
from pathlib import Path

import cv2
import numpy as np

import sv1_common as C

SCENES = [(28, 100, "New tissue, half light: accurate"), (23, 300, "New tissue, half light: needle driver shifted, scissors better"),
          (32, 300, "Training tissue, full light: both needle drivers shifted")]
NAME = {"LND": "Large needle driver", "MND": "Mega needle driver", "Scissor": "Scissors", "ProGrasp": "ProGrasp forceps",
        "Forceps": "Forceps", "MicroForceps": "Micro forceps"}
N, FPS, MAIN, SIDE, CROP = 120, 20, (840, 592), 296, 240      # CROP: close-up side in original pixels
COL = [(102, 200, 60), (40, 170, 245)]                         # BGR: right tool, left tool
FONT, WHITE = cv2.FONT_HERSHEY_SIMPLEX, (255, 255, 255)
Path("figures").mkdir(exist_ok=True)
S = MAIN[0] / C.W
out = cv2.VideoWriter("figures/sv1_tracking.mp4", cv2.VideoWriter_fourcc(*"avc1"), FPS, (MAIN[0] + SIDE, MAIN[1]))
if not out.isOpened():
    raise SystemExit("This OpenCV build cannot write H.264 (avc1).")


def pt(p):
    return int(round(p[0])), int(round(p[1]))


def close_up(raw, k, centre):
    """Square crop that follows the tool smoothly; no overlay, so the jaws stay visible."""
    if np.isfinite(k).all():
        c = k[1:].mean(0)
        centre = c if centre is None else 0.85 * centre + 0.15 * c
    c = np.array([C.W / 2, C.H / 2]) if centre is None else centre
    x, y = (int(np.clip(c[j] - CROP / 2, 0, lim - CROP)) for j, lim in ((0, C.W), (1, C.H)))
    return cv2.resize(raw[y:y + CROP, x:x + CROP], (SIDE, SIDE), interpolation=cv2.INTER_CUBIC), centre


for i, start, title in SCENES:
    v = cv2.VideoCapture(f"data/raw/{i:06d}/left_video.mp4")
    lab, tr = np.load(f"data/labels/{i:06d}.npz")["left"], np.load(f"data/tracks/{i:06d}.npz")["left_kalman"]
    centre = [None, None]
    for t in range(start + N):
        ok, raw = v.read()
        if not ok:
            break
        if t < start:
            continue
        im = cv2.resize(raw, MAIN, interpolation=cv2.INTER_AREA)
        side = [None, None]
        for m in range(2):
            side[m], centre[m] = close_up(raw, tr[t - 1, m], centre[m])
            cv2.rectangle(side[m], (0, 0), (SIDE - 1, SIDE - 1), COL[m], 3)
            cv2.rectangle(side[m], (0, 0), (SIDE, 28), (30, 30, 30), -1)
            cv2.putText(side[m], NAME[C.TRAJ[i][m]] + (" (right)" if m == 0 else " (left)"), (10, 20), FONT, 0.5, COL[m], 1, cv2.LINE_AA)
            k = tr[t - 1, m] * S                               # track row t - 1 = video frame t
            tail = tr[max(start - 1, t - 25):t, m, 3:].mean(1) * S
            for a, b in zip(tail[:-1], tail[1:]):
                if np.isfinite([a, b]).all():
                    cv2.line(im, pt(a), pt(b), COL[m], 1, cv2.LINE_AA)
            for a, b in C.SKELETON:
                if np.isfinite(k[[a, b]]).all():
                    cv2.line(im, pt(k[a]), pt(k[b]), COL[m], 2, cv2.LINE_AA)
            for q in k:
                if np.isfinite(q).all():
                    cv2.circle(im, pt(q), 4, COL[m], -1, cv2.LINE_AA)
            for q in lab[t, m] * S:
                if np.isfinite(q).all():
                    cv2.circle(im, pt(q), 6, WHITE, 1, cv2.LINE_AA)
        cv2.rectangle(im, (0, 0), (MAIN[0], 54), (30, 30, 30), -1)
        cv2.putText(im, title, (12, 22), FONT, 0.6, WHITE, 1, cv2.LINE_AA)
        cv2.putText(im, "dots: tracked keypoints   white rings: labels   captured step by step, not real time", (12, 44), FONT, 0.45,
                    (215, 215, 215), 1, cv2.LINE_AA)
        out.write(np.hstack([im, np.vstack([side[1], side[0]])]))  # left tool on top
        if i == 28 and t == start + 60:                        # thumbnail for the projects page
            cv2.imwrite("figures/thumb.jpg", im[54:], [cv2.IMWRITE_JPEG_QUALITY, 88])
    v.release()
out.release()
print(f"saved figures/sv1_tracking.mp4 ({Path('figures/sv1_tracking.mp4').stat().st_size / 1e6:.1f} MB)")
