import csv
import math
import sys
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import LogFormatterMathtext, NullLocator

root = Path(__file__).resolve().parent / "results"
metrics = ["Objective Value", "Queries", "Adaptive Rounds"]
algorithms = ["ComParK-NM", "ENE (1/10)", "ENE (1/20)", "ENE (1/30)"]
names = ["ComParK-NM"] + [rf"ENE ($\varepsilon=1/{k}$)" for k in (10, 20, 30)]
styles = [("#065E9B", "o", "-", 3.0), ("#C88612", "v", "--", 3.9),
          ("#D15532", "P", ":", 4.1), ("#842849", "h", "-.", 4.1)]
x = list(range(1, 11))
data = {}
deviations = {}
with (root / "ene_movie.csv").open(encoding="utf-8-sig", newline="") as f:
    for row in csv.DictReader(f):
        key = int(row["Budget"]), row["Algorithm"]
        values = [float(row[k]) for k in metrics]
        if key in data or not all(math.isfinite(v) and v > 0 for v in values):
            raise ValueError(f"Invalid data for {key}")
        sd = [float(row[k + " SD"]) for k in metrics]
        if not all(math.isfinite(v) and v >= 0 for v in sd):
            raise ValueError(f"Invalid standard deviation for {key}")
        # Reject corrupted exports before replacing the figure. For ten
        # integer counts, the smallest positive sample SD is 1/sqrt(10).
        if any(0 < v < sys.float_info.min for v in sd):
            raise ValueError(f"Subnormal SD for {key}. Rebuild and run python run.py ene.")
        for metric, mean, spread in zip(metrics[1:], values[1:], sd[1:]):
            if (spread == 0 and not mean.is_integer()) or (0 < spread < 1 / math.sqrt(10) - 1e-12):
                raise ValueError(f"Inconsistent {metric} SD for {key}. Run python run.py ene.")
        data[key] = values
        deviations[key] = sd
if set(data) != {(b, a) for b in x for a in algorithms}:
    raise ValueError("Expected all ten budgets and four settings")

plt.rcParams.update({"pdf.fonttype": 42, "font.size": 8, "axes.linewidth": .55,
                     "axes.spines.right": False, "axes.spines.top": False,
                     "axes.edgecolor": "#414D59", "mathtext.fontset": "dejavusans"})
fig = plt.figure(figsize=(7.05, 2.25))
handles = []
for j, title in enumerate(metrics):
    ax = fig.add_axes(([.066, .405, .743][j], .238, .241, .544))
    ax.set_axisbelow(True)
    ax.grid(axis="y", lw=.55, color="#D8E1E7")
    for i, label in enumerate(algorithms):
        color, marker, ls, ms = styles[i]
        y = [data[b, label][j] for b in x]
        line, = ax.plot(x, y, lw=1.3 if not i else 1.05, color=color, marker=marker,
                        ms=ms, ls=ls, label=names[i], mew=.8, zorder=8-i,
                        markerfacecolor=color if not i else "white")
        sd = [deviations[b, label][j] for b in x]
        ax.errorbar(x, y, yerr=sd, fmt="none", ecolor=color, elinewidth=.9,
                    capsize=2.1, capthick=.8, alpha=.9, zorder=9+i*.01)
        if not j:
            handles.append(line)
    ax.set_title(title, fontsize=8.7, pad=3.4)
    ax.set_xlim(.52, 10.48)
    ax.set_xticks(x)
    ax.set_xlabel("Budget", fontsize=8, labelpad=1.5)
    ax.tick_params(labelsize=7.3, pad=2, length=2.3, width=.55)
    if j:
        ax.set_yscale("log")
        ax.yaxis.set_minor_locator(NullLocator())
        ax.set_yticks([10**e for e in ([2, 4, 6, 8, 10] if j == 1 else range(5))])
        ax.set_ylim((20, 3e10) if j == 1 else (.85, 2.1e4))
        ax.yaxis.set_major_formatter(LogFormatterMathtext())
    else:
        ax.set_ylim(-9, 173)
        ax.set_yticks([0, 40, 80, 120, 160])
fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(.5, 1.001), frameon=False,
           ncol=4, fontsize=8.35, columnspacing=1.6, handletextpad=.45, borderaxespad=.32)
fig.text(.5, .031, r"Movie Recommendation ($n = 80$)", color="#1B2A3A", ha="center", va="bottom",
         weight="bold", fontsize=9)
fig.savefig(root / "ene_movie.pdf", metadata={"Title": "Movie Recommendation (n = 80)", "CreationDate": None})
plt.close(fig)
