import re
import os
import sys
from collections import OrderedDict

import matplotlib
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))

PAT = re.compile(
    r"level\s+(\d+)%\s*\|\s*(\d+)/(\d+)\s+matches\s*\|\s*win\s+([\d.]+)%"
    r"\s*\|\s*draw\s+([\d.]+)%\s*\|\s*loss\s+([\d.]+)%"
)


def parse(path):
    levels = OrderedDict()
    with open(path) as f:
        for line in f:
            m = PAT.search(line)
            if not m:
                continue
            lvl, n, total, win, draw, loss = m.groups()
            levels.setdefault(int(lvl), []).append(
                (int(n), float(win), float(loss), int(total))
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

        fig, ax = plt.subplots(figsize=(9, 6))
        ax.plot(loss, win, color="lightgray", linewidth=1, zorder=1)
        cmap = plt.get_cmap("tab20" if len(counts) > 10 else "tab10")
        for i, (c, w, l) in enumerate(zip(counts, win, loss)):
            ax.scatter(l, w, color=cmap(i % cmap.N), s=60, edgecolor="k",
                       zorder=2, label=str(c))
        ax.legend(title="Match count", loc="center left",
                  bbox_to_anchor=(1.02, 0.5), fontsize=8)
        ax.set_xlabel("Loss rate (%)")
        ax.set_ylabel("Win rate (%)")
        ax.set_title(f"Level {lvl}% — win vs loss rate (up to {total} matches)")
        ax.grid(True, alpha=0.3)
        fig.tight_layout()
        out = os.path.join(HERE, f"{stem}_level_{lvl}.png")
        fig.savefig(out, dpi=150)
        print("saved", out)

    if matplotlib.get_backend().lower() != "agg":
        plt.show()


if __name__ == "__main__":
    main()
