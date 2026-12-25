"""手法を説明する3つの図を作る（論文用、英語）。数値はすべて実験と同じ推定・予測器・保存済みの結果から出す。
  example.pdf : 1つの配置（56）で、候補 → 触る → 更新 → 掴む点の選択、の流れ
  rules.pdf   : 同じ配置で、各規則が触る点を選ぶときに見る量（基本の部品と、箱が付いた部品）
  height.pdf  : 触った位置と、指先が止まった高さ（results/touch_sweep.jsonl）
使い方（リポジトリの直下で）: MUJOCO_GL=egl OBS_MODE=2 OBS_HEIGHT=5.5 OBS_NOISE=1 uv run python tools/fig_method.py"""
import os, sys, json, glob
os.environ.setdefault("MUJOCO_GL", "egl"); os.environ.setdefault("OBS_MODE", "2")
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."); sys.path.insert(0, ROOT); os.chdir(ROOT)
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import shelf as S, perception as P, partfilter as F, build_scene as bs, run_branch as RB, run_touchsel as RT

I = 56
INK, MUTED, GRID = "#1b1f24", "#5b6470", "#dfe3e8"
OURS, HITU, UNC = "#2a78d6", "#d1447a", "#eb6834"          # 図4（success_by_vis）と同じ色
FLG, BODY, BOXC = "#f6cf9d", "#e88a2a", "#7d93b8"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 6.5, "axes.titlesize": 7.2, "axes.titleweight": "bold", "axes.titlelocation": "left",
                     "axes.edgecolor": "#9aa3ad", "axes.linewidth": .6, "xtick.major.width": .5, "ytick.major.width": .5, "xtick.major.size": 2, "ytick.major.size": 2, "pdf.fonttype": 42})


def initial():
    """run_touchsel.trial と同じ手順・同じ乱数で、触る前の粒子を作る。"""
    lay = RB.layout(I); rng = np.random.default_rng(5000 + I)
    s = S.ShelfSim(RB.W, visible=lay["vis"], part=(lay["fl"], lay["L"]), dxy=(0, lay["dy"]), yaw_deg=lay["yaw"])
    RB.apply_phys(s, lay); F.use_predictor("predictor.pkl", s.front_x)
    cam, dep, cm, tm, occl = P.observe(s.m, s.d, s.cube, rng)
    _, zt = P.estimate_size(cam, dep, cm, tm); yaw0 = P.yaw_from_depth(cam, dep, cm, zt)
    est, _ = P.init_particles_part(cam, cm, occl, RB.W, zt, rng, (S.X_FRONT, S.Y0), RB.FL_R, RB.L_R, yaw0=yaw0)
    est, _ = P.refine_part_depth(est, cam, dep, cm, zt, s.front_x, bs.TABLE_TOP_Z + bs.SHELF_H, RB.FL_R, rng)
    return lay, est, rng


def stored(pat, rule):
    return next(r for f in glob.glob(pat) for r in map(json.loads, open(f)) if r["i"] == I and r["rule"] == rule)


def expected(parts, gc, tc):
    """各触る点での、触った後の最良の成功確率の期待値（partfilter.choose_touch_m と同じ計算）。"""
    Pm = F.prob_matrix(parts, gc); out = []
    for x, y in tc:
        out.append(sum(float(((lk := F.obs_lik(parts, x, y, o)) @ Pm).max()) / len(parts) for o in range(len(F.GROUPS))))
    return np.array(out)


def bars(ax, parts, w=None, n=40, seed=0):
    """候補を横棒で描く（本体の始まりの順）。横軸は、平均の手前の面からの距離[mm]。"""
    idx = np.sort(np.random.default_rng(seed).choice(len(parts), n, replace=False)); q = parts[idx]
    ww = np.ones(n) if w is None else w[idx]
    f0 = (q[:, 0] - x0) * 1000; b0 = f0 + q[:, 3] * 1000; e = b0 + q[:, 4] * 1000
    for k, j in enumerate(np.argsort(b0)):
        al = .18 + .82 * ww[j]
        ax.barh(k, b0[j] - f0[j], left=f0[j], height=.8, color=FLG, alpha=al, lw=0); ax.barh(k, e[j] - b0[j], left=b0[j], height=.8, color=BODY, alpha=al, lw=0)
    ax.set_ylim(-1, n + 1); ax.set_yticks([]); ax.set_xlim(-4, 58)


lay, est, rng = initial(); x0 = est[:, 0].mean()
r = stored("results/height/tsel_*.jsonl", "voi"); st = r["steps"][0]
gc, tc = F.axis_points(est), F.axis_points(est, step=.003)
(tx, ty), ev = F.choose_touch_m(est, gc, tc); ta = 3 * [i for i, q in enumerate(tc) if q == (tx, ty)][0]
print("touch", ta, "stored rel", st["touch_rel_mm"], "obs", st["obs_used"], "expected", round(ev, 3))
like = F.obs_lik(est, tx, ty, F.group_of(st["obs_used"])); post = F.update(est, tx, ty, st["obs_used"], rng)
gc2 = F.axis_points(post); p0, p1 = F.prob_matrix(est, gc).mean(0), F.prob_matrix(post, gc2).mean(0)
print("p before", p0.max().round(3), "after", p1.max().round(3), "stored p", round(st["p"], 3), "sd", ((est[:, 0] + est[:, 3]).std() * 1000).round(2), ((post[:, 0] + post[:, 3]).std() * 1000).round(2), st["body_front_sd_mm"])


A = np.arange(56)
SH = ta - st["touch_rel_mm"] / np.cos(np.radians(lay["yaw"]))      # 推定した手前の面を0とした軸での、本当の手前の面の位置[mm]
BF, BE = SH + lay["fl"] * 1000, SH + (lay["fl"] + lay["L"]) * 1000


def fig_example():
    fig = plt.figure(figsize=(7.16, 3.6)); g1 = fig.add_gridspec(1, 3, wspace=.16, left=.03, right=.992, top=.93, bottom=.62); g2 = fig.add_gridspec(1, 4, wspace=.3, left=.052, right=.992, top=.44, bottom=.09)
    up, dn = [fig.add_subplot(g1[k]) for k in range(3)], [fig.add_subplot(g2[k]) for k in range(4)]
    # 上段：候補（粒子）
    a = up[0]; bars(a, est); a.axvspan(-4, lay["vis"] * 1000, color="#cfe3f7", alpha=.6, lw=0, zorder=0)
    a.text(3, 41.6, "visible", ha="center", color=OURS, fontsize=6); a.text(34, 41.6, "hidden by the board", ha="center", color=MUTED, fontsize=6)
    a.set_title("(a) Candidates from the camera", pad=9)
    a = up[1]; w = like / like.max(); bars(a, est, w); a.axvline(ta, color=OURS, lw=1.1)
    a.annotate("touch: no-hit", (ta, 41), (ta + 3, 41.6), color=OURS, fontsize=6, va="bottom"); a.set_ylim(-1, 41)
    a.set_title("(b) Touch, and weigh the candidates", pad=9)
    a = up[2]; bars(a, post, seed=1); a.set_title("(c) Updated candidates", pad=9)
    for a in up:
        a.set_ylim(-1, 40); a.set_xlabel("position along the part (mm)", labelpad=1); a.set_ylabel("candidates", labelpad=2)
    from matplotlib.patches import Patch
    up[2].legend(handles=[Patch(color=FLG, label="flange"), Patch(color=BODY, label="body")], loc="lower right", bbox_to_anchor=(1.02, .965), ncol=2, columnspacing=1, fontsize=6, frameon=False, handlelength=1, borderpad=.1)
    # 下段：成功確率
    # (d) 代表的な長さ（本体15〜17mm）の部品を真上から見た図に、挟んだ点と成否を打つ
    a = dn[0]; Q = [json.loads(l) for f in sorted(glob.glob("results/gdata_*.jsonl")) for l in open(f)]; Q = [g for g in Q if .015 <= g["L"] <= .017]
    print("(d) all", len(Q), "b range", min(g["b"] for g in Q), max(g["b"] for g in Q)); Q = [Q[k] for k in np.random.default_rng(1).choice(len(Q), 260, replace=False)]
    a.barh(0, 20, left=0, height=20, color=FLG, alpha=.45, lw=0); a.barh(0, 16, left=20, height=20, color=BODY, alpha=.33, lw=0); a.plot([20, 20, 36, 36, 20], [-10, 10, 10, -10, -10], color="#8a4a0c", lw=.8)
    for ok, c, m in ((0, "#8b949e", "x"), (1, OURS, "o")):
        q = [g for g in Q if bool(g["success"]) == bool(ok)]; a.scatter([20 + g["u"] * 1000 for g in q], [g["b"] * 1000 for g in q], s=5, marker=m, color=c, lw=.5 if m == "x" else 0, alpha=.8)
    for y, d_ in ((-18.5, 1), (18.5, -1)):
        a.annotate("", (28, y + 8 * d_), (28, y), arrowprops=dict(arrowstyle="-|>", color=INK, lw=1, shrinkA=0, shrinkB=0, mutation_scale=6))
    a.text(30, 15, "pinch", fontsize=6, va="center"); a.text(6, 0, "flange", ha="center", va="center", fontsize=6, color="#8a4a0c"); a.text(-1, 16, "top view", fontsize=6, color=MUTED, va="center")
    a.set_xlim(-2, 46); a.set_ylim(-20, 20); a.set_xlabel("position along the part (mm)", labelpad=1); a.set_ylabel("lateral position (mm)", labelpad=0); a.set_title("(d) One body length", pad=10)
    a.legend(handles=[plt.Line2D([], [], ls="", marker="o", ms=2.5, color=OURS, label="succeeded"), plt.Line2D([], [], ls="", marker="x", ms=2.8, mew=.6, color="#8b949e", label="failed")], loc="lower left", fontsize=6, frameon=False, handletextpad=.1, borderpad=0, labelspacing=.2, bbox_to_anchor=(-.02, .01))
    a = dn[1]; G = [json.loads(l) for f in sorted(glob.glob("results/gdata_*.jsonl")) for l in open(f)]
    G = [g for g in G if abs(g["b"]) < .003]; rr = np.random.default_rng(0); G = [G[k] for k in rr.choice(len(G), 900, replace=False)]
    for ok, c, m, l in ((0, "#9aa3ad", "x", "failed"), (1, OURS, "o", "succeeded")):
        q = [g for g in G if bool(g["success"]) == bool(ok)]
        a.scatter([g["u"] * 1000 for g in q], [g["L"] * 1000 for g in q], s=5, marker=m, color=c, lw=.5 if m == "x" else 0, alpha=.75, label=l)
    lo, hi = 11.7, 20.3; a.set_xlim(-8, 27); a.set_ylim(lo, hi)          # 背景：部品を横から見た並び（本体の長さごとに、フランジ・本体・部品の外）
    a.fill([-8, 0, 0, -8], [lo, lo, hi, hi], color=FLG, alpha=.45, lw=0, zorder=0); a.fill([0, lo, hi, 0], [lo, lo, hi, hi], color=BODY, alpha=.33, lw=0, zorder=0)
    a.plot([0, 0], [lo, hi], color="#8a4a0c", lw=.8, zorder=1); a.plot([lo, hi], [lo, hi], color="#8a4a0c", lw=.8, zorder=1)
    for x, t in ((-4, "flange"), (8, "body"), (23, "table")):
        a.text(x, hi + .25, t, ha="center", va="bottom", fontsize=6, color="#8a4a0c" if x < 20 else MUTED, linespacing=.9)
    a.set_yticks([12, 14, 16, 18, 20]); a.set_xlabel("from the body front edge (mm)", labelpad=1); a.set_ylabel("body length (mm)", labelpad=1)
    a.set_title("(e) All body lengths", pad=10)
    a = dn[2]; o = np.argsort(est[:, 0] + est[:, 3]); cols = ("#7a3e06", "#d9731a", "#f0b06a")
    for k, (q, c) in enumerate(zip((.1, .5, .9), cols)):
        t = est[o[int(q * len(o))]][None]; f0 = (t[0, 0] - x0) * 1000
        a.plot(A, F.prob_matrix(t, gc)[0], color=c, lw=1.3)
        y = -.12 - .13 * k; b0 = f0 + t[0, 3] * 1000
        a.barh(y, t[0, 3] * 1000, left=f0, height=.09, color=FLG, lw=0); a.barh(y, t[0, 4] * 1000, left=b0, height=.09, color=c, lw=0)
    a.axhline(0, color="#9aa3ad", lw=.5); a.set_ylim(-.46, 1.05); a.set_yticks([0, .5, 1]); a.set_title("(f) $f_\\phi$, three candidates", pad=10)
    a = dn[3]; a.axvspan(BF, BE, color=BODY, alpha=.2, lw=0); a.text((BF + BE) / 2, .03, "true body", ha="center", fontsize=6, color="#8a4a0c")
    a.plot(A, p0, color=MUTED, lw=1.1, ls=(0, (4, 2))); a.plot(A, p1, color=OURS, lw=1.5)
    for p, c in ((p0, MUTED), (p1, OURS)):
        k = int(p.argmax()); a.plot(k, p[k], "o", ms=4, color=c)
    k = int(p1.argmax()); a.annotate("$g^*$", (k, p1[k]), (k + 2.2, p1[k] + .01), fontsize=8, color=OURS)
    a.text(4, .62, "before\ntouching", color=MUTED, fontsize=6, ha="center"); a.text(20, .8, "after", color=OURS, fontsize=6, ha="center")
    a.plot(A, np.full(56, -.045), "|", ms=3, mew=.5, color=INK); a.text(1, -.13, "$G$: every 1 mm", fontsize=6, va="center")
    a.axhline(0, color="#9aa3ad", lw=.5); a.set_ylim(-.19, 1.05); a.set_yticks([0, .5, 1]); a.set_title("(g) Average", pad=10)
    for a in dn[2:]:
        a.set_xlim(-4, 58); a.set_xlabel("grasp point $g$ (mm)", labelpad=1); a.set_ylabel("success probability", labelpad=1)
    for a in up + dn:
        a.spines[["top", "right"]].set_visible(False)
    fig.savefig("paper/figures/example.pdf"); plt.close(fig)


def fig_rules():
    rb = np.random.default_rng(71000 + I); box = np.column_stack([est, rb.uniform(*RT.GAP_R, len(est)), rb.uniform(*RT.BOX_R, len(est))])
    gp, bx = RT.box_dims(I); gp, bx = gp * 1000, bx * 1000
    fig, ax = plt.subplots(4, 2, figsize=(7.16, 3.5), sharex="col", gridspec_kw=dict(height_ratios=[.42, 1, 1, 1], width_ratios=[1, 1.9], hspace=.2, wspace=.09, left=.118, right=.985, top=.94, bottom=.095))
    for c, (P_, hi, name, res) in enumerate(((est, .055, "Basic part", "results/height"), (box, 0.137, "Part with a box", "results/box"))):
        tc_ = F.axis_points(P_, step=.003, hi=hi); T = 3 * np.arange(len(tc_))
        fine = F.axis_points(P_, step=.001, hi=hi); X = np.arange(len(fine))
        a = ax[0, c]; a.barh(0, BF - SH, left=SH, height=.35, align="edge", color=FLG, lw=0); a.barh(0, BE - BF, left=BF, height=1, align="edge", color=BODY, lw=0)
        a.text((BF + BE) / 2, .5, "body", ha="center", va="center", fontsize=6)
        if c:
            a.barh(0, gp, left=BE, height=.35, align="edge", color=FLG, lw=0); a.barh(0, bx, left=BE + gp, height=1, align="edge", color=BOXC, lw=0); a.text(BE + gp + bx / 2, .5, "box", ha="center", va="center", fontsize=6)
        a.set_ylim(0, 1.1); a.axis("off"); a.set_title(name, pad=2)
        occ = lambda q: np.array([RT.occupancy(P_, x, y) for x, y in q]); hit = lambda q: np.array([(F.touch_lik(P_, x, y, F.CENTER) + F.touch_lik(P_, x, y, F.OTHER)).mean() for x, y in q])
        for k, (nm, rule, col, fn, pick) in enumerate((("MaxUnc", "unc", UNC, occ, lambda v: v * (1 - v)), ("MaxUnc-Hit", "hitunc", HITU, hit, lambda v: v * (1 - v)), ("Ours", "voi", OURS, lambda q: expected(P_, gc, q), lambda v: v))):
            a = ax[k + 1, c]; v = fn(tc_); j = int(np.argmax(pick(v))); a.plot(X, fn(fine), color=col, lw=1.4)
            a.axvspan(BF, BE, color=BODY, alpha=.13, lw=0)
            if c: a.axvspan(BE + gp, BE + gp + bx, color=BOXC, alpha=.2, lw=0)
            a.axvline(T[j], color=col, lw=.8, ls=(0, (3, 2))); a.plot(T[j], v[j], "v" if k < 2 else "o", ms=4.5, color=col, zorder=5)
            got = stored(res + ("/tselhitunc_*.jsonl" if (rule == "hitunc" and not c) else "/tsel*.jsonl"), rule)["steps"][0]["touch_rel_mm"]
            print(name, nm, "picked", T[j], "stored", round(got, 1), "value", v[j].round(3), "p(hit)", hit([tc_[j]]).round(2), "exp", expected(P_, gc, [tc_[j]]).round(3))
            if k < 2:
                a.axhline(.5, color="#9aa3ad", lw=.6, ls=":"); a.set_ylim(0, 1.05); a.set_yticks([0, .5, 1])
            else:
                a.set_ylim(.65, .97); a.set_yticks([.7, .8, .9])
            if not c:
                a.set_ylabel({0: "MaxUnc:\ntall section\nbelow point", 1: "MaxUnc-Hit:\nfinger hits", 2: "Ours:\nexpected\nsuccess"}[k], color=col, rotation=0, ha="right", va="center", labelpad=3)
            else:
                a.set_yticklabels([])
            a.spines[["top", "right"]].set_visible(False); a.set_xlim(-3, 58 if not c else 137)
        ax[0, c].set_xlim(*ax[1, c].get_xlim()); ax[3, c].set_xlabel("touch point along the part (mm)", labelpad=1)
    fig.savefig("paper/figures/rules.pdf"); plt.close(fig)


def fig_height():
    D = [json.loads(l) for l in open("results/touch_sweep.jsonl")]; x = np.array([d["a"] for d in D]); z = np.array([d["tip_z"] for d in D]); h = z >= 5.5
    fig, a = plt.subplots(figsize=(3.45, 1.95)); fig.subplots_adjust(left=.105, right=.985, top=.97, bottom=.165)
    a.barh(0, 20, left=0, height=4, align="edge", color=FLG, lw=0); a.barh(0, 16, left=20, height=20, align="edge", color=BODY, alpha=.75, lw=0)
    a.text(28, 9, "body", ha="center"); a.text(3.2, 1.0, "flange", ha="center", fontsize=6)
    a.axhline(5.5, color=INK, lw=.7, ls=(0, (4, 2))); a.text(-3.5, 6.1, "5.5 mm", fontsize=6)
    a.plot(x, z, color=MUTED, lw=.8, zorder=3); a.scatter(x[h], z[h], s=13, color=OURS, zorder=4, label="hit"); a.scatter(x[~h], z[~h], s=13, facecolor="white", edgecolor=HITU, lw=1, zorder=4, label="no-hit")
    for p, q, t in ((9, 20, "11 mm"), (36, 48, "12 mm")):
        a.annotate("", (p, 23), (q, 23), arrowprops=dict(arrowstyle="<->", lw=.7, color=INK, shrinkA=0, shrinkB=0, mutation_scale=5)); a.text((p + q) / 2, 23.8, t, ha="center", fontsize=6); a.plot([p, p], [0, 23.5], color=INK, lw=.4, ls=":"); a.plot([q, q], [0, 23.5], color=INK, lw=.4, ls=":")
    a.set_xlim(-4, 58); a.set_ylim(0, 26.5); a.set_yticks([0, 5, 10, 15, 20]); a.set_xlabel("touch point along the part (mm)", labelpad=1); a.set_ylabel("height (mm)", labelpad=1)
    a.legend(loc="upper left", fontsize=6, frameon=False, handletextpad=.1, borderpad=0, bbox_to_anchor=(0, .93)); a.spines[["top", "right"]].set_visible(False)
    fig.savefig("paper/figures/height.pdf"); plt.close(fig)


if __name__ == "__main__":
    fig_example(); fig_rules(); fig_height(); print("保存: paper/figures/example.pdf, rules.pdf, height.pdf")
