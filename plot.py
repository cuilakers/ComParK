from pathlib import Path
import csv
import math
import sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import NullLocator, FuncFormatter, LogFormatterSciNotation

root = Path(sys.argv[1]) if len(sys.argv)>1 else Path("results")
methods = ["ComParK-NM", "ParSKP", "AST", "ParKnapsack"]
colors = ["#065E9B", "#C75113", "#77519F", "#148065"]
metrics = ["Objective Value", "Queries", "Adaptive Rounds"]
curves = {}
deviations = {}
apps = []
for app in ("cut", "movie"):
    path = root/(app+".csv")
    if not path.is_file():
        continue
    with path.open(encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            key = app, float(r["Budget (%)"]), r["Algorithm"]
            curves[key] = [float(r[m]) for m in metrics]
            deviations[key] = [float(r[m + " SD"]) for m in metrics]
    if any(key[0]==app for key in curves):
        apps.append(app)
if not apps:
    sys.exit("No results found.")


plt.rcParams.update({"font.size":8.2,"pdf.fonttype":42,"axes.linewidth":.55,
    "axes.spines.right":False,"axes.spines.top":False,"axes.edgecolor":"#414D59",
    "xtick.major.size":2.5,"ytick.major.size":2.5,"xtick.major.width":.55,"ytick.major.width":.55})
titles = {"movie": "Movie Recommendation", "cut": "Maximum Weighted Cut"}
budgets = {a: sorted({b for app,b,_ in curves if app == a}) for a in apps}
row_heights = [2.09 + (.14 if len(budgets[a]) > 6 else 0) for a in apps]
height = .14 + sum(row_heights)
fig = plt.figure(figsize=(7.05, height))
legend = {}
top = .49
for i,a in enumerate(apps):
    x = budgets[a]
    for j,metric in enumerate(metrics):
        ax = fig.add_axes([[.073,.409,.746][j],1-(top+1.15)/height,.236,1.15/height])
        ax.grid(axis="y",lw=.55,color="#D8E1E7")
        ax.set_axisbelow(True)
        mean_lines = []
        for h,k in enumerate(methods):
            if not all((a,b,k) in curves for b in x):
                continue
            y = [curves[a,b,k][j]/(1000 if j==0 else 1) for b in x]
            line, = ax.plot(x,y,color=colors[h],label=k,marker="osD^"[h],ls=["-","--",":","-."][h],
                    lw=[1.35,1.1,1.15,1][h],ms=[3,4.35 if j!=2 else 3.7,6.2 if j==1 else 4.4,3.8][h],mew=.85,
                    markerfacecolor=colors[h] if h==0 else "white",zorder=8-h)
            sd = [deviations[a,b,k][j]/(1000 if j==0 else 1) for b in x]
            ax.errorbar(x,y,yerr=sd,fmt="none",ecolor=colors[h],elinewidth=.9,
                        capsize=2.1,capthick=.8,alpha=.9,zorder=9+h*.01)
            mean_lines.append(line)
            legend.setdefault(k,line)
        if len(x)>2 and not all(math.isclose(x[k]-x[k-1],x[1]-x[0]) for k in range(2,len(x))):
            ax.set_xscale("log")
        ax.margins(x=.08,y=.115)
        if j and all(v>0 for line in mean_lines for v in line.get_ydata()):
            ax.set_yscale("log")
            ax.yaxis.set_minor_locator(NullLocator())
            lo,hi = ax.get_ylim()
            ticks = [10**p for p in range(math.ceil(math.log10(lo)),math.floor(math.log10(hi))+1)]
            if len(ticks)>1:
                ax.set_yticks(ticks)
                ax.yaxis.set_major_formatter(LogFormatterSciNotation(base=10))
            else:
                ticks = sorted(set(float(v) for line in mean_lines for v in line.get_ydata()))
                ax.set_yticks(ticks[::max(1,math.ceil(len(ticks)/4))])
                ax.yaxis.set_major_formatter(FuncFormatter(lambda v,_:f"{v:g}"))
        ax.set_title(["Objective Value (×1,000)","Queries","Adaptive Rounds"][j],fontsize=8.7,pad=3.2)
        ax.set_xticks(x,[f"{v:g}" for v in x],rotation=30 if len(x)>6 else 0)
        ax.xaxis.set_minor_locator(NullLocator())
        ax.tick_params(labelsize=7.4,pad=2)
        ax.set_xlabel("Budget (%)",fontsize=7.9,labelpad=1)
    caption = (f"({chr(97+i)}) " if len(apps)>1 else "") + titles[a]
    top += row_heights[i]
    fig.text(.5, 1-(top-.465)/height, caption, fontsize=9.1, weight="bold",
             va="center", ha="center", color="#1B2A3A")
fig.legend(handles=list(legend.values()),loc="upper center",bbox_to_anchor=(.5,1-.012/height),
           frameon=False,ncol=4,fontsize=8.6,columnspacing=2.15,handletextpad=.5,borderaxespad=.35)
fig.savefig(root/"exp.pdf")
plt.close(fig)
