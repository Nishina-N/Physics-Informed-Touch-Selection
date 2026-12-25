"""240 配置で、各規則が1回目にどこを触り、その後の把持が成功したかの分布。
使い方: uv run python tools/fig_touch_hist.py [出力先]（保存済みの results/height と results/box だけを使う）"""
import glob, json, os, sys
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
os.chdir(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
OUT = sys.argv[1] if len(sys.argv) > 1 else "paper/figures/touch_hist.pdf"
INK, FAIL, BODY = "#1b1f24", "#1b1f24", "#e88a2a"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 6.5, "axes.linewidth": .6, "axes.edgecolor": "#9aa3ad", "xtick.major.size": 2, "ytick.major.size": 2, "pdf.fonttype": 42})


COS = {r["i"]: np.cos(np.radians(r["yaw_true_deg"])) for r in map(json.loads, open("results/camera_accuracy.jsonl"))}      # 棚の奥行き → 部品の軸に沿った距離（paper/make_numbers.py と同じ）


def load(d, rule):
    R = {}
    for f in sorted(glob.glob(f"results/{d}/tsel*.jsonl")):
        for r in map(json.loads, open(f)):
            if r["rule"] == rule: R[r["i"]] = r
    assert len(R) == 240, (d, rule, len(R))
    x = np.array([r["steps"][0]["touch_rel_mm"] / COS[r["i"]] - r["body_mm"][1] for r in R.values()])      # 本体の奥の縁を0とした位置[mm]
    return x, np.array([bool(r["steps"][0]["success"]) for r in R.values()])


fig, ax = plt.subplots(4, 2, figsize=(3.5, 3.75), sharex=True, sharey=True, gridspec_kw=dict(hspace=.14, wspace=.08, left=.105, right=.99, top=.95, bottom=.09))
B = np.arange(-50, 116, 5)
for c, (d, name) in enumerate((("height", "Basic part"), ("box", "Part with a box"))):
    for k, (rule, nm, col) in enumerate((("voi", "Ours", "#2a78d6"), ("hitunc", "MaxUnc-Hit", "#d1447a"), ("unc", "MaxUnc", "#eb6834"), ("rand", "Random", "#1baf7a"))):
        a = ax[k, c]; x, ok = load(d, rule); a.axvspan(-16, 0, color=BODY, alpha=.22, lw=0); a.axvline(12, color=INK, lw=.6, ls=":")
        a.hist([x[ok], x[~ok]], B, stacked=True, color=[col, FAIL], rwidth=.88)
        assert x.min() >= B[0] and x.max() <= B[-1]; far = x > 12; print(name, nm, "範囲", x.min().round(1), x.max().round(1), "12mm以上奥", far.sum(), f"{far.mean():.0%}", "成功", ok[far].mean() if far.any() else None, "それ以外", ok[~far].mean().round(3), "失敗", (~ok).sum(), "うち奥", (~ok & far).sum())
        a.text(.98, .93, f"{nm}\n{np.floor(ok.mean() * 1000 + .5) / 10:.1f}% success", transform=a.transAxes, ha="right", va="top", color=col, fontsize=6.5, linespacing=1.3); a.spines[["top", "right"]].set_visible(False)
        if k == 0: a.set_title(name, loc="left", fontsize=7.2, fontweight="bold", pad=3)
ax[0, 0].text(-8, ax[0, 0].get_ylim()[1] * .97, "body", ha="center", va="top", fontsize=6, color="#8a4a0c")
ax[3, 0].set_xlim(-50, 115); fig.supylabel("layouts", fontsize=6.5, x=.005); fig.supxlabel("first touch, from the back edge of the body (mm)", fontsize=6.5, y=.005)
fig.savefig(OUT); print("保存:", OUT)
