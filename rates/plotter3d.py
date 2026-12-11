import re
import os
import sys
from collections import OrderedDict

import matplotlib
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d.art3d import Poly3DCollection

MARGIN = 1.0  # percentage points allowed off the final (center) point


def draw_cube(ax, center, half):
    cx, cy, cz = center
    xs = (cx - half, cx + half)
    ys = (cy - half, cy + half)
    zs = (cz - half, cz + half)
    v = [(x, y, z) for x in xs for y in ys for z in zs]
    # vertex index = 4*ix + 2*iy + iz
    faces = [
        [v[0], v[1], v[3], v[2]], [v[4], v[5], v[7], v[6]],  # x-min / x-max
        [v[0], v[1], v[5], v[4]], [v[2], v[3], v[7], v[6]],  # y-min / y-max
        [v[0], v[2], v[6], v[4]], [v[1], v[3], v[7], v[5]],  # z-min / z-max
    ]
    ax.add_collection3d(Poly3DCollection(
        faces, facecolor="tab:blue", edgecolor="tab:blue",
        alpha=0.06, linewidths=0.8))

HERE = os.path.dirname(os.path.abspath(__file__))

PATS = [
    re.compile(
        r"level\s+(\d+)%\s*\|\s*(\d+)/(\d+)\s+matches\s*\|\s*win\s+([\d.]+)%"
        r"\s*\|\s*draw\s+([\d.]+)%\s*\|\s*loss\s+([\d.]+)%"
    ),
    re.compile(
        r"evaluator\s+(\d+)%\s*\|\s*(\d+)/(\d+)\s+matches\s*\|\s*W\s+([\d.]+)%"
        r"\s+D\s+([\d.]+)%\s+L\s+([\d.]+)%"
    ),
]


def parse(path):
    levels = OrderedDict()
    with open(path) as f:
        for line in f:
            m = next((m for m in (r.search(line) for r in PATS) if m), None)
            if not m:
                continue
            lvl, n, total, win, draw, loss = m.groups()
            levels.setdefault(int(lvl), []).append(
                (int(n), float(win), float(loss), int(total), float(draw))
            )
    return levels


def main():
    if len(sys.argv) < 2:
        sys.exit(f"usage: {sys.argv[0]} <cleaned.log>")
    log = sys.argv[1]
    stem = os.path.splitext(os.path.basename(log))[0]
    levels = parse(log)
    for lvl, pts in levels.items():
        counts = [p[0] for p in pts]
        loss = [p[2] for p in pts]
        win = [p[1] for p in pts]
        total = pts[0][3]

        draw = [p[4] for p in pts]
        fig = plt.figure(figsize=(10, 7))
        ax = fig.add_subplot(111, projection="3d")
        ax.plot(win, draw, loss, color="lightgray", linewidth=1, zorder=1)
        cmap = plt.get_cmap("YlOrRd")  # yellow (low) -> orange -> red (high)
        lo, hi = min(counts), max(counts)
        for c, w, d, l in zip(counts, win, draw, loss):
            shade = (c - lo) / (hi - lo) if hi > lo else 0.0
            shade = 0.15 + 0.85 * shade  # skip the near-white start of YlOrRd
            ax.scatter(w, d, l, color=cmap(shade), s=60, edgecolor="k",
                       label=str(c))

        # Cube of +/- MARGIN around the point with the highest match count
        ci = counts.index(hi)
        center = (win[ci], draw[ci], loss[ci])
        draw_cube(ax, center, MARGIN)

        # Lowest match count (other than the center) inside the cube
        inside = [c for c, w, d, l in zip(counts, win, draw, loss)
                  if c != hi
                  and abs(w - center[0]) <= MARGIN
                  and abs(d - center[1]) <= MARGIN
                  and abs(l - center[2]) <= MARGIN]
        if inside:
            verdict = (f"Lowest match count within ±{MARGIN:g}% of the "
                       f"{hi}-match point: {min(inside)}")
        else:
            verdict = (f"No other point within ±{MARGIN:g}% of the "
                       f"{hi}-match point")
        fig.suptitle(verdict, fontsize=12, fontweight="bold")
        ax.legend(title="Match count", loc="center left",
                  bbox_to_anchor=(1.02, 0.5), fontsize=8)
        ax.set_xlabel("Win rate (%)")
        ax.set_ylabel("Draw rate (%)")
        ax.set_zlabel("Loss rate (%)", labelpad=10)
        ax.set_title(f"Level {lvl}% — win/draw/loss rate (up to {total} matches)")
        fig.tight_layout()
        out = os.path.join(HERE, f"{stem}_3d_level_{lvl}.png")
        fig.savefig(out, dpi=150)
        print("saved", out)

    if matplotlib.get_backend().lower() != "agg":
        plt.show()


if __name__ == "__main__":
    main()
