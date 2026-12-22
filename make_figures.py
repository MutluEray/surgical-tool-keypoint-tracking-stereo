"""SV1 step 6a: figures for the project page, from results/*.json and data/. Writes figures/*.png."""
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

import sv1_common as C

INK, MUTED, TEAL, AMBER, GREY = "#15232D", "#56636B", "#0B6B66", "#B7791F", "#8C989E"
plt.rcParams.update({"font.family": "sans-serif", "font.size": 9, "axes.labelsize": 9, "axes.titlesize": 9, "axes.titlelocation": "left",
                     "legend.fontsize": 8, "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "legend.frameon": False, "axes.edgecolor": INK,
                     "axes.labelcolor": INK, "text.color": INK, "xtick.color": INK, "ytick.color": INK, "axes.spines.top": False,
                     "axes.spines.right": False, "savefig.dpi": 300, "savefig.bbox": "tight"})
OUT = Path("figures")
OUT.mkdir(exist_ok=True)
SHORT = {"MicroForceps": "micro forceps", "Forceps": "forceps", "LND": "needle driver", "MND": "mega driver", "Scissor": "scissors", "ProGrasp": "ProGrasp"}
EXAMPLE, WIN = 23, slice(300, 420)              # trajectory chosen at step 0, before any result


def js(n):
    return json.loads(Path(f"results/{n}.json").read_text())


def letter(ax, s):
    ax.text(-0.02, 1.13, s, transform=ax.transAxes, fontweight="bold", fontsize=11, ha="right")


def tools(k):
    a, b = C.TRAJ[int(k)][:2]
    return SHORT[a] if a == b else f"{SHORT[a]} + {SHORT[b]}"


def accuracy():
    o = js("offset")
    ks = list(o)
    y = np.array([-j - (0.8 if o[k]["set"] == "test" else 0) - (0.8 if int(k) >= 30 else 0) - (0.8 if int(k) >= 32 else 0) for j, k in enumerate(ks)])
    b, a = np.array([o[k]["before"] for k in ks]), np.array([o[k]["after"] for k in ks])
    fig, ax = plt.subplots(figsize=(7.0, 4.9))
    ax.hlines(y, a, b, color="#C9D1CE", lw=2, zorder=1)
    ax.scatter(b, y, s=38, color=AMBER, zorder=3, label="as measured")
    ax.scatter(a, y, s=34, marker="D", color=TEAL, zorder=3, label="after removing each tool's fixed offset (exploratory)")
    ax.set_yticks(y, [f"{int(k)}  {tools(k)}" for k in ks])
    ax.set_xlim(0, max(b) * 1.42)
    for ids, name in ((C.DEV_IDS, "dev: training tissue"), (C.TEST_GROUPS["A_new_bg_half_light"], "test A: new tissue, half light"),
                      ([30, 31], "test B: new tissue, full light"), ([32, 33], "test C: training tissue, full light")):
        yy = [q for q, k in zip(y, ks) if int(k) in ids]
        ax.text(max(b) * 1.41, np.mean(yy), name.replace(": ", ":\n"), ha="right", va="center", fontsize=8, color=MUTED)
    ax.set_xlabel("median keypoint error, frames 501–1000 (pixels, 1400 px wide image)")
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.0), ncol=2, handletextpad=0.3)
    fig.savefig(OUT / "fig1_accuracy.png")
    plt.close(fig)


def tracking():
    r = js("track_test")
    T, B = r["table"], r["burst"]
    g, tr = np.load(f"data/labels/{EXAMPLE:06d}.npz")["left"][1:], np.load(f"data/tracks/{EXAMPLE:06d}.npz")
    fig, ax = plt.subplots(1, 3, figsize=(7.2, 2.7), gridspec_kw={"width_ratios": [1.5, 1, 1], "wspace": 0.55})
    t = np.arange(len(g))[WIN]
    ax[0].axhline(0, color=GREY, lw=1, ls="--")
    for v, col, lw, n in ((tr["left_raw"], AMBER, 0.9, "raw detection"), (tr["left_kalman"], TEAL, 1.6, "Kalman")):
        ax[0].plot(t, (v[: len(g)] - g[: len(v)])[WIN, 0, 3, 0], color=col, lw=lw, label=n)
    ax[0].set(xlabel=f"video frame ({EXAMPLE:06d})", ylabel="x error of one tip (px)", title="Error over 120 frames")
    ax[0].margins(y=0.22)
    ax[0].legend(loc="upper center", ncol=2, fontsize=7, handlelength=1.3, columnspacing=0.8, handletextpad=0.4)
    names = ["label", "raw", "ema", "kalman"]
    J = np.array([[T[k]["label_jitter"] if n == "label" else T[k][n]["jitter"] for n in names] for k in T])
    ax[1].plot(range(4), J.T, color="#C9D1CE", lw=0.8, zorder=1)
    for j, col in enumerate((GREY, AMBER, INK, TEAL)):
        ax[1].scatter(np.full(len(J), j), J[:, j], s=13, color=col, zorder=2)
    ax[1].set_xticks(range(4), ["label", "raw", "expon.", "Kalman"], rotation=30, ha="right", rotation_mode="anchor")
    ax[1].set_ylim(0, J.max() * 1.08)
    ax[1].set(ylabel="jitter (px)", title=f"Jitter, {len(J)} test videos")
    L = [5, 15, 30]
    for m, col, mk, n in (("hold", AMBER, "o", "hold last"), ("kalman", TEAL, "D", "Kalman")):
        E = np.array([[B[k][str(x)][m] for x in L] for k in B])
        ax[2].plot(L, E.T, color=col, lw=0.5, alpha=0.3)
        ax[2].plot(L, E.mean(0), color=col, lw=2, marker=mk, ms=5, label=n)
    ax[2].set_xticks(L)
    ax[2].set_ylim(0)
    ax[2].set(xlabel="frames without detection", ylabel="error during gap (px)", title="Bridging gaps")
    ax[2].legend(loc="upper left")
    [letter(q, s) for q, s in zip(ax, "abc")]
    fig.savefig(OUT / "fig2_tracking.png")
    plt.close(fig)


def stereo():
    r = js("stereo_test")["trajectories"]
    cal = C.load_calib(f"data/raw/{EXAMPLE:06d}/StereoCalibrationDVRK.ini")
    rec, lab, tr = C.rectification(cal), np.load(f"data/labels/{EXAMPLE:06d}.npz"), np.load(f"data/tracks/{EXAMPLE:06d}.npz")
    fig, ax = plt.subplots(1, 2, figsize=(7.2, 3.0), gridspec_kw={"width_ratios": [1.5, 1], "wspace": 0.35})
    P = {"raw detections": (tr["left_raw"], tr["right_raw"], AMBER, 0.6, "-"), "Kalman": (tr["left_kalman"], tr["right_kalman"], TEAL, 1.4, "-"),
         "triangulated labels": (lab["left"][1:], lab["right"][1:], INK, 1.2, "--")}
    for n, (l, q, col, lw, ls) in P.items():
        k = min(len(l), len(q))
        Z = C.triangulate(l[:k], q[:k], cal, rec)[0][:, 0, 3, 2]
        ax[0].plot(Z, color=col, lw=lw, label=n, ls=ls)
        if n.startswith("tri"):
            lo, hi = np.nanpercentile(Z, [1, 99])
    ax[0].set_ylim(lo - 25, hi + 40)
    ax[0].set(xlabel=f"video frame ({EXAMPLE:06d})", ylabel="depth of one tip (mm)", title="Depth from two views")
    ax[0].legend(loc="upper left", ncol=3, fontsize=7, handlelength=1.2, columnspacing=0.7)
    x, y = (np.array([v["tips_same_frames"][s] for v in r.values()]) for s in ("S1_mm", "S2_mm"))
    lim = [2, 120]
    ax[1].plot(lim, lim, color=GREY, lw=1, ls="--")
    ax[1].scatter(x, y, s=30, color=TEAL, zorder=3)
    ax[1].set(xscale="log", yscale="log", xlim=lim, ylim=lim, xlabel="two detections (mm)", ylabel="one detection + dense matching (mm)", title="Tip error, one dot per test video")
    tk = [2, 5, 10, 20, 50, 100]
    ax[1].set_xticks(tk, tk)
    ax[1].set_yticks(tk, tk)
    ax[1].minorticks_off()
    ax[1].text(110, 2.3, f"above line:\ntwo detections\nbetter ({int((x < y).sum())} of {len(x)})", fontsize=7.5, color=MUTED, ha="right")
    [letter(q, s) for q, s in zip(ax, "ab")]
    fig.savefig(OUT / "fig3_stereo.png")
    plt.close(fig)


def latency():
    t = js("timing")["timing"]
    rows = []
    if Path("results/timing_fast.json").exists():
        f = js("timing_fast")["timing"]
        rows += [(f"{d}, faster resize*", f[f"{k}_S1"]) for k, d in (("mps", "GPU"), ("cpu", "CPU")) if f"{k}_S1" in f][:1]
    rows = [("GPU, as planned", t["mps_S1"])] + rows + [("CPU, as planned", t["cpu_S1"])]
    stages = [("resize", "resize", AMBER), ("detect", "detect both views", TEAL), ("associate + Kalman", None, INK), ("3D", None, INK)]
    fig, ax = plt.subplots(figsize=(7.0, 0.55 * len(rows) + 1.3))
    for j, (n, r) in enumerate(rows):
        x = 0
        for s, lab_, col in stages:
            w = r[s]["median_ms"]
            ax.barh(-j, w, left=x, color=col, height=0.55)
            if lab_ and j == 0:
                ax.text(x + w / 2, 0.42, lab_, ha="center", va="bottom", fontsize=8, color=col, zorder=5, bbox=dict(fc="white", ec="none", pad=1))
            x += w
        q = r["TOTAL without decoding"]
        ax.plot([q["p95_ms"]] * 2, [-j - 0.27, -j + 0.27], color=INK, lw=1.5)
        ax.text(max(x, q["p95_ms"]) + 1.2, -j, f"{1000 / q['median_ms']:.0f} pairs/s", va="center", fontsize=8, zorder=5, bbox=dict(fc="white", ec="none", pad=1))
    ax.axvline(33.3, ymax=0.8, color=MUTED, lw=1, ls="--")
    ax.text(33.8, -len(rows) + 0.42, "33.3 ms: 30 pairs/s", fontsize=8, color=MUTED, va="center")
    ax.set_yticks([-j for j in range(len(rows))], [n for n, _ in rows])
    ax.set_ylim(-len(rows) + 0.2, 0.85)
    ax.set_xlim(0, max(r["TOTAL without decoding"]["p95_ms"] for _, r in rows) * 1.18)
    ax.set_xlabel("time per stereo pair (ms): bars = median, black tick = 95th percentile")
    fig.savefig(OUT / "fig4_latency.png")
    plt.close(fig)


for f in (accuracy, tracking, stereo, latency):
    try:
        f()
        print("saved", f.__name__)
    except FileNotFoundError as e:
        print(f"skipped {f.__name__}: {e.filename} is missing")
