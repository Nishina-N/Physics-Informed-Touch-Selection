"""Result figures for the paper, computed from results/*.jsonl.

Usage (from the repository root):
  python paper/make_figures.py        -> paper/figures/success_by_vis.pdf, paper/figures/calibration.pdf
Results come from results/height (hit/no-hit read from the fingertip height, the paper's main setting); set RES to use another folder.
"""
import glob, json, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.join(os.path.dirname(__file__), "..")
OUT = os.path.join(ROOT, "paper", "figures")
RES = os.environ.get("RES", "results/height")
VIS = (10.0, 15.0, 20.0, 25.0)
RULES = [("voi", "Ours", "#2a78d6", ""), ("geom", "Ours-Distance", "#eda100", ""), ("fixshape", "Ours-FixedShape", "#8a5cc2", ""),
         ("hitunc", "MaxUnc-Hit", "#d1447a", ""), ("unc", "MaxUnc", "#eb6834", "//"), ("rand", "Random", "#1baf7a", "..")]
INK, MUTED, GRID = "#1d2120", "#5f6763", "#e2e3dd"

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8, "axes.edgecolor": MUTED, "axes.labelcolor": INK,
                     "xtick.color": MUTED, "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False,
                     "hatch.linewidth": 0.6, "pdf.fonttype": 42})


def load(pattern):
    return [json.loads(l) for f in sorted(glob.glob(os.path.join(ROOT, pattern))) for l in open(f)]


def success_by_vis():
    show = [r for r in RULES if r[0] in ("voi", "hitunc", "unc", "rand")]
    marks = {"voi": "o", "hitunc": "v", "unc": "s", "rand": "^"}
    groups = [f"{v:.0f} mm" for v in VIS] + ["All"]
    fig, axes = plt.subplots(2, 1, figsize=(3.45, 3.5), sharex=True)
    w = 0.19
    for ax, title, files in ((axes[0], "Basic part", (f"{RES}/tsel_*.jsonl", f"{RES}/tselhitunc_*.jsonl")), (axes[1], "Part with a box", ("results/box/tsel*.jsonl",))):
        by = {}
        for f in files:
            for r in load(f):
                by.setdefault(r["i"], {})[r["rule"]] = r
        ids = sorted(by); vis = np.array([by[i]["voi"]["vis"] for i in ids])
        for j, (key, name, col, _) in enumerate(show):       # dot plot: the axis need not start at zero
            s = np.array([by[i][key]["steps"][0]["success"] for i in ids], float)
            vals = [s[vis == v].mean() * 100 for v in VIS] + [s.mean() * 100]
            x = np.arange(len(groups)) + (j - 1.5) * w
            ax.plot(x, vals, linestyle="none", marker=marks[key], markersize=5.5, color=col, markeredgecolor="white", markeredgewidth=0.8, label=name, zorder=3)
            for xi, v in zip(x, vals):
                ax.text(xi, v - 3, f"{v:.0f}", ha="center", va="top", fontsize=5.5, color=INK)
        ax.axvline(len(VIS) - 0.5, color=GRID, linewidth=0.8)
        ax.set_title(title, fontsize=7.5, color=INK, loc="left", pad=3)
        ax.set_ylim(40, 103); ax.set_yticks(range(40, 101, 20)); ax.grid(axis="y", color=GRID, linewidth=0.6, zorder=0)
        print("success_by_vis.pdf", title, len(ids), "layouts")
    axes[1].set_xticks(np.arange(len(groups)), groups); axes[1].set_xlabel("Visible length of the flange", color=MUTED)
    fig.supylabel("Success after 1 touch (%)", fontsize=8, color=INK)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="upper center", ncol=4, fontsize=6.5, frameon=False, handletextpad=0.2, columnspacing=1.0)
    fig.tight_layout(pad=0.3, rect=(0.03, 0, 1, 0.95))
    fig.savefig(os.path.join(OUT, "success_by_vis.pdf"))


def calibration():
    R = load(f"{RES}/branch_[0-9].jsonl")
    P = np.array([s["p"] for r in R for s in r["steps"]]); S = np.array([s["success"] for r in R for s in r["steps"]], float)
    edges = [0, .6, .7, .8, .9, .95, 1.0001]
    fig, ax = plt.subplots(figsize=(3.45, 2.2))
    ax.plot([0, 1], [0, 1], color=MUTED, linewidth=0.8, linestyle="--", zorder=1, label="Perfect calibration")
    xs, ys, ns = [], [], []
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (P >= lo) & (P < hi)
        if m.sum():
            xs.append(P[m].mean()); ys.append(S[m].mean()); ns.append(int(m.sum()))
    ax.plot(xs, ys, color="#2a78d6", linewidth=2, marker="o", markersize=5, zorder=3, label=f"Ours ({len(P)} grasps)")
    for k, (x, y, n) in enumerate(zip(xs, ys, ns)):
        # keep the labels off the dashed line and off each other: first point below right, last point straight above
        off, ha = ((5, -8), "left") if k == 0 else ((0, 6), "center") if k == len(xs) - 1 else ((-4, 5), "right")
        ax.annotate(f"n={n}", (x, y), textcoords="offset points", xytext=off, ha=ha, fontsize=6, color=MUTED)
    brier = float(np.mean((P - S) ** 2))
    ax.set_xlabel("Predicted success probability (particle average)")
    ax.set_ylabel("Observed success rate")
    ax.set_xlim(0.2, 1.04); ax.set_ylim(0, 1.12); ax.set_yticks(np.arange(0, 1.01, 0.2))
    ax.grid(color=GRID, linewidth=0.6, zorder=0)
    ax.legend(loc="upper left", fontsize=6.5, frameon=False)
    ax.text(0.98, 0.04, f"Brier score {brier:.3f}", transform=ax.transAxes, ha="right", fontsize=7, color=INK)
    fig.tight_layout(pad=0.3)
    fig.savefig(os.path.join(OUT, "calibration.pdf"))
    print("calibration.pdf", len(P), "grasps, Brier", round(brier, 3), list(zip(ns, np.round(xs, 2), np.round(ys, 2))))


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    success_by_vis()
    calibration()
