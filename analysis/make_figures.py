# The README figures, drawn from evidence/summary.json and evidence/sample_frame.npz (both written
# by check_mid360.py from Isaac Sim 6.1 captures). Every number plotted is measured; nothing simulated.
#
# Run: python analysis/make_figures.py     -> docs/images/*.png

import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
EVID = os.path.join(ROOT, "evidence")
OUT = os.path.join(ROOT, "docs", "images")
# Categorical slots in fixed order (validated: CVD separation >= 11.8, normal-vision >= 23.8;
# contrast vs white < 3:1 for slots 2-4, so every series also carries a text label or legend).
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600"]
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"

plt.rcParams.update({
    "font.size": 10, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
    "ytick.color": INK2, "text.color": INK, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
    "legend.frameon": False, "figure.dpi": 160, "savefig.bbox": "tight",
})


def end_label(ax, x, y, text, color):
    ax.annotate(text, (x, y), xytext=(6, 0), textcoords="offset points", va="center", color=INK,
                fontsize=9)
    ax.plot([x], [y], "o", ms=5, color=color, mec="white", mew=1.5)


def fig_coverage(s):
    """FOV coverage over time: the twin builds up coverage like the real sensor; 6.1 native doesn't."""
    fig, ax = plt.subplots(figsize=(7.5, 3.8))
    runs = [("s4", "4 lasers, streamed (this repo)", SERIES[0]),
            ("s1_updates", "1 laser, streamed", SERIES[2]),
            ("c1_example_optics", "1 laser, Isaac Sim 6.1 native (s001 forever)", SERIES[1])]
    for exp, label, color in runs:
        cov = np.array(s[exp]["coverage"]) * 100
        t = np.arange(1, len(cov) + 1) * 0.1
        ax.plot(t, cov, lw=2, color=color, solid_capstyle="round")
        end_label(ax, t[-1], cov[-1], f"{label}: {cov[-1]:.0f}%", color)
    ax.set_xlim(0, 4.0)
    ax.set_ylim(0, 100)
    ax.set_xlabel("time (s)")
    ax.set_ylabel("FOV cells hit at least once (%)")
    ax.set_title("Coverage builds up only when the pattern keeps moving", loc="left", fontsize=11)
    ax.text(0, -0.2, "1° × 1° cells over the Mid-360 FOV (360° × −7…52°). Measured in Isaac Sim 6.1, closed 6 × 4 × 3 m room.",
            transform=ax.transAxes, fontsize=8, color=INK2)
    fig.savefig(os.path.join(OUT, "coverage.png"))
    plt.close(fig)


def fig_frame_order(s):
    """Which pattern frame each captured 0.1 s frame came from."""
    fig, ax = plt.subplots(figsize=(7.5, 3.4))
    for exp, label, color in [("s4", "streamed: pattern frame 0, 1, 2 … 39, then wraps (all 4 lasers)", SERIES[0]),
                              ("c1_example_optics", "Isaac Sim 6.1 native: always frame 0 (state s001)", SERIES[1])]:
        rows = [r for r in s[exp]["frames"] if r["lasers"][0]]
        t = [r["t"] for r in rows]
        f = [r["lasers"][0]["pattern_frame"] for r in rows]
        ax.step(t, f, where="post", lw=2, color=color, label=label)
        if exp == "s4":                      # the other three lasers sit exactly on top
            for k in (1, 2, 3):
                fk = [r["lasers"][k]["pattern_frame"] for r in rows]
                assert fk == f, "lasers out of step"
    ax.set_xlim(0, 4.5)
    ax.set_ylim(-2, 42)
    ax.set_xlabel("capture time (s)")
    ax.set_ylabel("pattern frame played")
    ax.legend(loc="upper left", fontsize=9)
    ax.set_title("Every frame matched to the pattern frame it came from (0 stray points)", loc="left", fontsize=11)
    fig.savefig(os.path.join(OUT, "frame_order.png"))
    plt.close(fig)


def fig_yield(s):
    """Points per frame / emitters, through the investigation."""
    runs = [("c1", "Asset with fallback optics"),
            ("ctl_example", "NVIDIA Example_Solid_State, same room"),
            ("c1_example_optics", "+ the Example's 5 optics settings"),
            ("c1_stream", "Streamed, written on sim time (late)"),
            ("c1_stream0", "Streamed, on the sensor clock, at the boundary"),
            ("c1_stream1", "Streamed, on the sensor clock, 1 tick early"),
            ("s4", "4 lasers streamed (EmitterStateStreamer)"),
            ("s4_housing", "4 lasers streamed, housing active")]
    labels = [lab for _, lab in runs][::-1]
    vals = [s[e]["yield_median"] * 100 for e, _ in runs][::-1]
    fig, ax = plt.subplots(figsize=(7.5, 3.9))
    bars = ax.barh(labels, vals, color=SERIES[0], height=0.62)
    for b, v in zip(bars, vals):
        ax.text(v + 1, b.get_y() + b.get_height() / 2, f"{v:.1f}%", va="center", fontsize=9, color=INK)
    ax.set_xlim(0, 112)
    ax.set_xlabel("points per 0.1 s frame / emitters (median)")
    ax.grid(axis="y", visible=False)
    ax.set_title("Yield: the optics fix, then the one-tick timing rule", loc="left", fontsize=11)
    fig.savefig(os.path.join(OUT, "yield.png"))
    plt.close(fig)


def fig_pointcloud():
    """One streamed 0.1 s frame of all 4 lasers in the test room, top and side view."""
    d = np.load(os.path.join(EVID, "sample_frame.npz"))
    az, el, r, laser = np.radians(d["az"]), np.radians(d["el"]), d["dist"], d["laser"]
    o = d["sensor_pos"][laser]
    p = o + r[:, None] * np.stack([np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)], 1)
    hx, hy, h = d["room"][0] / 2, d["room"][1] / 2, d["room"][2]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(9, 3.6), gridspec_kw={"width_ratios": [1.5, 1]})
    for k in range(4):
        m = laser == k
        a1.scatter(p[m, 0], p[m, 1], s=0.6, color=SERIES[k], label=f"laser {k}", rasterized=True)
        a2.scatter(p[m, 0], p[m, 2], s=0.6, color=SERIES[k], rasterized=True)
    for ax, (w, hh) in ((a1, (hy, None)), (a2, (None, h))):
        ax.set_aspect("equal")
        ax.grid(False)
    a1.plot([-hx, hx, hx, -hx, -hx], [-hy, -hy, hy, hy, -hy], color=INK2, lw=1)
    a2.plot([-hx, hx, hx, -hx, -hx], [0, 0, h, h, 0], color=INK2, lw=1)
    so = d["sensor_pos"][0]
    for ax, xy in ((a1, (so[0], so[1])), (a2, (so[0], so[2]))):
        ax.plot(*xy, marker="^", ms=8, color=INK, mec="white")
    a1.set_title(f"Top view (x, y), one 0.1 s frame: {len(r):,} points", loc="left", fontsize=10)
    a2.set_title("Side view (x, z)", loc="left", fontsize=10)
    a1.set_xlabel("x (m)"); a1.set_ylabel("y (m)"); a2.set_xlabel("x (m)"); a2.set_ylabel("z (m)")
    a1.legend(loc="upper left", markerscale=12, fontsize=8, ncol=4, bbox_to_anchor=(0, -0.18))
    fig.savefig(os.path.join(OUT, "pointcloud_room.png"))
    plt.close(fig)


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    s = json.load(open(os.path.join(EVID, "summary.json")))
    fig_coverage(s)
    fig_frame_order(s)
    fig_yield(s)
    fig_pointcloud()
    print("wrote", sorted(os.listdir(OUT)))
