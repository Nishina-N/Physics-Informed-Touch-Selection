"""Every number in the paper, computed from the stored results and written as LaTeX macros and tables.

Usage (from the repository root): python paper/make_numbers.py
Writes paper/numbers.tex (macros), paper/table_rules.tex, paper/table_count.tex, paper/table_obs.tex.

Settings (one folder of results each):
  Main  = results/height          hit/no-hit read from the fingertip stop height (>= 5.5 mm), 1 mm reading error (main setting)
  Clean = results/height_nonoise  same without reading error; only Ours and MaxUnc
  Geo   = results/obs2            hit/no-hit read from the contacted geometry
  Mid   = results/obs3            three outcomes (miss / body / flange) from geometry; only Ours and MaxUnc
  Rich  = results                 four outcomes (miss / body-center / body-other / flange) from geometry (reference)
Statistics: paired differences by layout; 95% bootstrap CI over layouts (3,000 resamples, a fresh
numpy default_rng(0) for every comparison); McNemar's exact test on discordant layouts.
"""
import glob, json, os, re
import numpy as np
from scipy.stats import binomtest

ROOT = os.path.join(os.path.dirname(__file__), "..")
VIS = (10.0, 15.0, 20.0, 25.0)
SETTINGS = {"Main": "results/height", "Clean": "results/height_nonoise", "Geo": "results/obs2", "Mid": "results/obs3", "Rich": "results"}
RULES = ("voi", "unc", "rand", "geom", "fixshape")
NAME = {"voi": "Ours", "unc": "Unc", "rand": "Rand", "geom": "Geom", "fixshape": "Fix", "hitunc": "HitUnc"}
MAC = []


def load(pat):
    return [json.loads(l) for f in sorted(glob.glob(os.path.join(ROOT, pat))) for l in open(f)]


def frac3(x):                     # percent with one decimal, rounded half up (213/240 = 88.75% -> 88.8%)
    from decimal import Decimal, ROUND_HALF_UP
    return float(Decimal(repr(round(float(x), 6))).quantize(Decimal("0.1"), ROUND_HALF_UP))


def pct(x):
    return f"{frac3(x):.1f}\\%"


def sgn(x):
    v = frac3(x)
    return "0.0" if v == 0 else f"{v:+.1f}".replace("-", "$-$")


def fp(p):
    return "p<0.001" if p < 0.001 else f"p={p:.3f}"


def paired(a, b):
    rng = np.random.default_rng(0)
    d = np.asarray(a, float) - np.asarray(b, float)
    bs = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(3000)]
    w, l = int((d > 0).sum()), int((d < 0).sum())
    p = binomtest(w, w + l, 0.5).pvalue if w + l else 1.0
    return d.mean() * 100, np.percentile(bs, 2.5) * 100, np.percentile(bs, 97.5) * 100, w, l, p


def ci(t):
    m, lo, hi, *_ = t
    return f"{sgn(m)} [{sgn(lo)}, {sgn(hi)}]"


def full(t):
    m, lo, hi, w, l, p = t
    return f"{sgn(m)} points (95\\% CI [{sgn(lo)}, {sgn(hi)}]; discordant {w} vs.\\ {l}; McNemar ${fp(p)}$)"


WORD = {"10": "Ten", "15": "Fifteen", "20": "Twenty", "25": "TwentyFive", "08": "Eight", "085": "EightFive", "09": "Nine", "095": "NineFive"}


def mac(name, val):                # LaTeX command names cannot hold digits: Vis10 -> VisTen, C085 -> CEightFive
    name = re.sub(r"\d+", lambda m: WORD[m.group()], name)
    MAC.append(f"\\newcommand{{\\{name}}}{{{val}}}")


def tsel(setting):
    d = SETTINGS[setting]
    by = {}
    for pat in ("tsel_*.jsonl", "tselgeom_*.jsonl", "tselfixshape_*.jsonl"):
        for r in load(f"{d}/{pat}"):
            by.setdefault(r["i"], {})[r["rule"]] = r
    return by


def touch_rules(setting):
    """Main comparison: success after 1 and 2 touches, paired differences, per visibility, touch analysis."""
    by = tsel(setting)
    rules = [r for r in RULES if all(r in v for v in by.values())] if by else []
    ids = sorted(i for i, v in by.items() if all(r in v for r in rules))
    S = lambda ru, k: np.array([by[i][ru]["steps"][k]["success"] for i in ids], float)
    vis = np.array([by[i]["voi"]["vis"] for i in ids])
    P = setting
    mac(f"{P}N", len(ids))
    for ru in rules:
        n = NAME[ru]
        mac(f"{P}{n}One", pct(S(ru, 0).mean() * 100)); mac(f"{P}{n}Two", pct(S(ru, 1).mean() * 100))
        mac(f"{P}{n}SD", f"{np.median([by[i][ru]['steps'][0]['body_front_sd_mm'] for i in ids]):.1f}\\,mm")
        for v in VIS:
            mac(f"{P}{n}Vis{int(v)}", f"{S(ru, 0)[vis == v].mean() * 100:.0f}\\%")
        if ru != "voi":
            for k, kn in ((0, "One"), (1, "Two")):
                t = paired(S("voi", k), S(ru, k))
                mac(f"{P}D{n}{kn}", full(t)); mac(f"{P}D{n}{kn}Short", f"{sgn(t[0])} points"); mac(f"{P}D{n}{kn}CI", ci(t))
            for v in VIS:
                m = vis == v
                mac(f"{P}D{n}Vis{int(v)}", ci(paired(S("voi", 0)[m], S(ru, 0)[m])))
    if "geom" in rules:
        mac(f"{P}GeomVsUnc", full(paired(S("geom", 0), S("unc", 0))))
        br = lambda ru: float(np.mean([(by[i][ru]["steps"][0]["p"] - by[i][ru]["steps"][0]["success"]) ** 2 for i in ids]))
        mac(f"{P}BrierOursOne", f"{br('voi'):.3f}"); mac(f"{P}BrierGeomOne", f"{br('geom'):.3f}")
    if "fixshape" in rules:
        mac(f"{P}FixVsUnc", full(paired(S("fixshape", 0), S("unc", 0))))
    # where the first touch lands, relative to the true body (outside = >=3 mm before the front edge or >=5 mm past the back edge)
    for ru in ("voi", "unc"):
        # touch_rel_mm is measured along the depth axis; touches lie on the part axis, so divide by cos(true yaw)
        cosy = {r["i"]: np.cos(np.radians(r["yaw_true_deg"])) for r in load("results/camera_accuracy.jsonl")}
        rel = np.array([by[i][ru]["steps"][0]["touch_rel_mm"] / cosy[i] for i in ids])
        f0 = np.array([by[i][ru]["body_mm"][0] for i in ids]); b0 = np.array([by[i][ru]["body_mm"][1] for i in ids])
        out = (rel <= f0 - 3) | (rel >= b0 + 5); mid = np.abs(rel - (f0 + b0) / 2) <= 5
        obs = np.bincount([by[i][ru]["steps"][0]["obs"] for i in ids], minlength=4) / len(ids) * 100
        n = NAME[ru]
        ins = (rel - f0 + 11 >= 5) & (b0 + 12 - rel >= 5)      # at least 5 mm inside both ends of the range where the finger hits the body
        mac(f"{P}{n}Inside", f"{ins.mean() * 100:.0f}\\%")
        mac(f"{P}{n}Outside", f"{out.mean() * 100:.0f}\\%"); mac(f"{P}{n}Mid", f"{mid.mean() * 100:.0f}\\%")
        for o, on in zip(range(4), ("Miss", "Center", "Pad", "Flange")):
            mac(f"{P}{n}Obs{on}", f"{obs[o]:.0f}\\%")
        same = np.mean([abs(by[i][ru]["steps"][1]["touch_rel_mm"] - by[i][ru]["steps"][0]["touch_rel_mm"]) / cosy[i] < 2 for i in ids]) * 100
        mac(f"{P}{n}SameSecond", f"{same:.0f}\\%")
        body_hit = np.mean([by[i][ru]["steps"][0]["obs"] in (1, 2) for i in ids]) * 100
        mac(f"{P}{n}BodyHit", f"{body_hit:.0f}\\%")
    # failures moving the part, and the part motion during touching, pooled over Ours/MaxUnc/Random and both touches
    F = [s for i in ids for ru in ("voi", "unc", "rand") if ru in rules for s in by[i][ru]["steps"] if not s["success"]]
    mv = np.array([s["moved_mm"] for s in F if s.get("moved_mm") is not None])
    mac(f"{P}FailN", len(F)); mac(f"{P}FailMoved", f"{(mv > 10).mean() * 100:.0f}\\%"); mac(f"{P}FailMedian", f"{np.median(mv):.0f}\\,mm")
    tm = [s["touch_moved_total_mm"] for i in ids for ru in rules for s in by[i][ru]["steps"] if s.get("touch_moved_total_mm") is not None]
    if P == "Main":
        tm += [s["touch_moved_total_mm"] for r in load("results/height/tselhitunc_*.jsonl") for s in r["steps"]]
    if tm:
        mac(f"{P}TouchMovedTotal", f"{max(tm):.1f}\\,mm"); mac(f"{P}TouchMovedMedian", f"{np.median(tm):.2f}\\,mm")
    # time to a completed grasp (every 12th layout, Ours)
    sub = [i for i in ids if i % 12 == 0]
    for k, kn in ((0, "One"), (1, "Two")):
        mac(f"{P}Time{kn}", f"{np.median([by[i]['voi']['steps'][k]['t_end'] for i in sub]):.1f}\\,s")
    mac(f"{P}TimeN", len(sub))
    return by, ids, rules


def rules_table(by, ids):
    rows = [("voi", "yes", "grasp (lookahead)", "network"), ("hitunc", "yes", "outcome uncertainty", "network"), ("unc", "yes", "shape uncertainty", "network"),
            ("rand", "yes", "random", "network"),
            ("fixshape", "no (mid-range)", "grasp (lookahead)", "network"), ("geom", "yes", "grasp (lookahead)", "distance rule")]
    hu = {r["i"]: r for r in load("results/height/tselhitunc_*.jsonl")}
    S = lambda ru, k: np.array([(hu[i] if ru == "hitunc" else by[i][ru])["steps"][k]["success"] for i in ids], float)
    body = []
    for ru, shp, crit, model in rows:
        body += {"voi": ["\\multicolumn{7}{@{}l}{\\emph{Rules that differ in where they touch}} \\\\"], "fixshape": ["\\midrule\n\\multicolumn{7}{@{}l}{\\emph{\\Ours{} with one part replaced}} \\\\"]}.get(ru, [])
        diff = "---" if ru == "voi" else ci(paired(S("voi", 0), S(ru, 0)))
        body.append(f"\\{NAME[ru] if ru != 'voi' else 'Ours'}{{}} & {shp} & {crit} & {model} & "
                    f"{pct(S(ru, 0).mean() * 100)} & {pct(S(ru, 1).mean() * 100)} & {diff} \\\\")
    tab = ("\\begin{table*}[t]\n\\caption{Touch rules with hit/no-hit touches: what each estimates and how it chooses touches, and grasp success "
           f"after one and two touches ({len(ids)} paired layouts). The last column is \\Ours{{}} minus the rule after one touch, with a 95\\% bootstrap CI.}}\n"
           "\\label{tab:rules}\n\\centering\n\\small\n\\begin{tabular}{@{}lllllll@{}}\n\\toprule\n"
           "Rule & Hidden shape estimated & Touch criterion & Success model & 1 touch & 2 touches & \\Ours{} $-$ rule \\\\\n\\midrule\n"
           + "\n".join(body).replace("\\Rand{}", "\\Rand").replace("\\Unc{}", "\\Unc").replace("\\HitUnc{}", "\\HitUnc").replace("\\Geom{}", "\\Geom").replace("\\Fix{}", "\\Fix").replace("\\Ours{}", "\\Ours")
           + "\n\\bottomrule\n\\end{tabular}\n\\end{table*}\n")
    open(os.path.join(ROOT, "paper", "table_rules.tex"), "w").write(tab)


def branch(setting):
    """Number of touches and stopping, calibration, failures (120 layouts, Ours touching up to four times)."""
    R = sorted(load(f"{SETTINGS[setting]}/branch_[0-9].jsonl"), key=lambda r: r["i"])
    if not R:
        return
    P = setting
    def pick(r, rule):
        st = r["steps"]
        if rule[0] == "B":
            return st[rule[1]]
        for s in st:
            if s["p"] >= rule[1] or s["k"] == len(st) - 1:
                return s
    conds = [("A: no touch", ("B", 0), "A"), ("B1: 1 touch", ("B", 1), "Bone"), ("B2: 2 touches", ("B", 2), "Btwo"),
             ("B3: 3 touches", ("B", 3), "Bthree"), ("B4: 4 touches", ("B", 4), "Bfour")] + \
            [(f"C({t})", ("C", t), "C" + str(t).replace(".", "")) for t in (0.8, 0.85, 0.9, 0.95)]
    vis = np.array([r["vis"] for r in R])
    rows = []
    succ = {}
    for label, rule, key in conds:
        ch = [pick(r, rule) for r in R]
        s = np.array([c["success"] for c in ch], float); k = np.array([c["k"] for c in ch], float)
        succ[key] = (s, k)
        per = " / ".join(f"{s[vis == v].mean() * 100:.0f}" for v in VIS)
        rows.append(f"{label} & {pct(s.mean() * 100)} & {k.mean():.2f} & {per}\\% \\\\")
        mac(f"{P}Count{key}", pct(s.mean() * 100)); mac(f"{P}Count{key}Touches", f"{k.mean():.2f}")
        for v in VIS:
            mac(f"{P}Count{key}Vis{int(v)}", f"{s[vis == v].mean() * 100:.0f}\\%")
    mac(f"{P}CountN", len(R))
    # post hoc: two touches when only 10 mm is visible, one otherwise (the visible length is known from the camera)
    sv = np.array([r["steps"][2 if r["vis"] == 10 else 1]["success"] for r in R], float)
    mac(f"{P}CountVisRule", pct(sv.mean() * 100)); mac(f"{P}CountVisRuleTouches", f"{np.mean([2 if r['vis'] == 10 else 1 for r in R]):.2f}")
    # predicted vs observed success after one touch at v = 10 mm
    m10 = [r for r in R if r["vis"] == 10]
    mac(f"{P}TenPredOne", f"{np.mean([r['steps'][1]['p'] for r in m10]):.2f}"); mac(f"{P}TenObsOne", f"{np.mean([r['steps'][1]['success'] for r in m10]):.2f}")
    for a, b in (("Btwo", "Bone"), ("C085", "Bone"), ("C09", "Bone"), ("C085", "Btwo"), ("C09", "Btwo"), ("C095", "Btwo")):
        t = paired(succ[a][0], succ[b][0])
        dk = succ[a][1].mean() - succ[b][1].mean()
        mac(f"{P}Diff{a}{b}", f"{ci(t)}, ${fp(t[5])}$, {f'{dk:+.2f}'.replace('-', '$-$')} touches")
        mac(f"{P}DiffFull{a}{b}", full(t))
        mac(f"{P}Diff{a}{b}Ja", f"{ci(t)}（${fp(t[5])}$、触った回数の差 {f'{dk:+.2f}'.replace('-', '$-$')} 回）")
    tab = ("\\begin{table}[t]\n\\caption{Number of touches and stopping with hit/no-hit touches (" + str(len(R)) + " layouts)}\n\\label{tab:count}\n"
           "\\centering\n\\small\n\\begin{tabular}{@{}lccc@{}}\n\\toprule\nCondition & Success & Touches & By $v$ = 10/15/20/25\\,mm \\\\\n\\midrule\n"
           + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n\\end{table}\n")
    if setting == "Main":
        open(os.path.join(ROOT, "paper", "table_count.tex"), "w").write(tab)
    Pp = np.array([s["p"] for r in R for s in r["steps"]]); Ss = np.array([s["success"] for r in R for s in r["steps"]], float)
    mac(f"{P}Brier", f"{np.mean((Pp - Ss) ** 2):.3f}"); mac(f"{P}CalibN", len(Pp))
    hi = Pp >= 0.9; lo = Pp < 0.6
    mac(f"{P}CalibHiShare", f"{hi.mean() * 100:.0f}\\%"); mac(f"{P}CalibHiObs", f"{Ss[hi].mean() * 100:.0f}\\%")
    mac(f"{P}CalibLoN", int(lo.sum())); mac(f"{P}CalibLoObs", f"{Ss[lo].mean() * 100:.0f}\\%" if lo.any() else "---")
    F = [s for r in R for s in r["steps"] if not s["success"]]
    mv = np.array([s["moved_mm"] for s in F if s["moved_mm"] is not None])
    mac(f"{P}BranchFailN", len(F)); mac(f"{P}BranchFailMoved", f"{(mv > 10).mean() * 100:.0f}\\%"); mac(f"{P}BranchFailMedian", f"{np.median(mv):.0f}\\,mm")
    tm = [s["touch_moved_mm"] for r in R for s in r["steps"] if "touch_moved_mm" in s]
    mac(f"{P}PressMoved", f"{max(tm):.2f}\\,mm")
    b1fail = [r for r in R if not r["steps"][1]["success"]]
    mac(f"{P}BoneFailN", len(b1fail))


def obs_table():
    """Same layouts, Ours and MaxUnc, with 2, 3 and 4 touch outcomes."""
    order = ("Main", "Clean", "Geo", "Mid", "Rich")
    shown = ("Main", "Clean", "Geo", "Rich")           # rows of the table; Mid is not reported
    sets = {s: tsel(s) for s in order}
    ids = sorted(set.intersection(*[set(i for i, v in sets[s].items() if {"voi", "unc"} <= set(v)) for s in sets]))
    S = lambda s, ru, k: np.array([sets[s][i][ru]["steps"][k]["success"] for i in ids], float)
    label = {"Main": "Hit/no-hit, fingertip height, 1\\,mm reading error (main)", "Clean": "Hit/no-hit, fingertip height, exact",
             "Geo": "Hit/no-hit, contact checked in the simulator", "Mid": "3: miss / body / flange", "Rich": "Four outcomes, contact checked in the simulator (reference)"}
    rows = []
    for s in shown:
        rows.append(f"{label[s]} & {pct(S(s, 'voi', 0).mean() * 100)} & {pct(S(s, 'voi', 1).mean() * 100)} & "
                    f"{pct(S(s, 'unc', 0).mean() * 100)} & {pct(S(s, 'unc', 1).mean() * 100)} & {ci(paired(S(s, 'voi', 0), S(s, 'unc', 0)))} \\\\")
    for ru in ("voi", "unc"):
        for k, kn in ((0, "One"), (1, "Two")):
            mac(f"RichGain{NAME[ru]}{kn}", full(paired(S("Rich", ru, k), S("Main", ru, k))))
            mac(f"GeoGain{NAME[ru]}{kn}", full(paired(S("Main", ru, k), S("Geo", ru, k))))
            mac(f"CleanGain{NAME[ru]}{kn}", full(paired(S("Clean", ru, k), S("Main", ru, k))))
    for s_ in ("Geo", "Clean", "Mid"):
        mac(f"{s_}DUncOneCI", ci(paired(S(s_, "voi", 0), S(s_, "unc", 0))))
        for ru in ("voi", "unc"):
            for k, kn in ((0, "One"), (1, "Two")):
                mac(f"{s_}{NAME[ru]}{kn}", pct(S(s_, ru, k).mean() * 100))
    # how often the height reading changed the outcome against the contacted geometry (Ours, both touches)
    st = [x for i in ids for x in sets["Main"][i]["voi"]["steps"]]
    mac("HeightFlips", sum((x["obs"] in (1, 2)) != (x["obs_used"] == 1) for x in st)); mac("HeightTouches", len(st))
    mac("NoiseFlips", sum((x["tip_z_mm"] >= 5.5) != (x["obs_used"] == 1) for x in st))   # the 1 mm reading error changed the outcome
    tab = ("\\begin{table}[t]\n\\caption{Effect of how the touch outcome is determined, used both in the simulated observation and in the belief update "
           f"({len(ids)} paired layouts). Success after one and two touches; last column: \\Ours{{}} minus \\Unc{{}} after one touch.}}\n"
           "\\label{tab:obs}\n\\centering\n\\footnotesize\n\\setlength{\\tabcolsep}{3pt}\n\\begin{tabular}{@{}p{0.28\\linewidth}ccccl@{}}\n\\toprule\n"
           "Outcomes & \\multicolumn{2}{c}{\\Ours} & \\multicolumn{2}{c}{\\Unc} & Difference \\\\\n & 1 & 2 & 1 & 2 & (1 touch) \\\\\n\\midrule\n"
           + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n\\end{table}\n")
    open(os.path.join(ROOT, "paper", "table_obs.tex"), "w").write(tab)


def box_part():
    """MaxUnc-Hit on the basic part (results/height) and all rules on the part with a non-graspable box (results/box; plan in results/box/PLAN.md)."""
    base = {}
    for pat in ("tsel_*.jsonl", "tselhitunc_*.jsonl"):
        for r in load(f"results/height/{pat}"):
            base.setdefault(r["rule"], {})[r["i"]] = r
    box = {}
    for r in load("results/box/tsel*.jsonl"):
        box.setdefault(r["rule"], {})[r["i"]] = r
    ids = sorted(base["voi"])
    rules = ("voi", "hitunc", "unc", "rand")
    assert all(sorted(D[ru]) == ids for D in (base, box) for ru in rules)
    S = lambda D, ru, k: np.array([D[ru][i]["steps"][k]["success"] for i in ids], float)
    M = lambda D, ru, k: np.array([max(s["touch_moved_total_mm"] for s in D[ru][i]["steps"][:k + 1]) for i in ids])
    rows = []
    for ru in rules:
        rows.append(f"\\{NAME[ru]} & " + " & ".join(pct(S(D, ru, k).mean() * 100) for D in (base, box) for k in (0, 1)) + " \\\\")
    for D, dn in ((base, "Main"), (box, "Box")):
        for ru in rules:
            n = NAME[ru]
            if D is box or ru == "hitunc":
                for k, kn in ((0, "One"), (1, "Two")):
                    mac(f"{dn}{n}{kn}", pct(S(D, ru, k).mean() * 100))
                    if ru != "voi":
                        t = paired(S(D, "voi", k), S(D, ru, k)); mac(f"{dn}D{n}{kn}", full(t)); mac(f"{dn}D{n}{kn}CI", ci(t))
        mac(f"{dn}HitVsUnc", full(paired(S(D, "hitunc", 0), S(D, "unc", 0))))
    mac("MainHitUncHit", f"{np.mean([base['hitunc'][i]['steps'][0]['obs_used'] == 1 for i in ids]) * 100:.0f}\\%")
    mac("MainUncHit", f"{np.mean([base['unc'][i]['steps'][0]['obs_used'] == 1 for i in ids]) * 100:.0f}\\%")
    for v in VIS:
        m = np.array([box["voi"][i]["vis"] == v for i in ids])
        mac(f"BoxHitUncVis{int(v)}", f"{S(box, 'hitunc', 0)[m].mean() * 100:.0f}\\%"); mac(f"BoxOursVis{int(v)}", f"{S(box, 'voi', 0)[m].mean() * 100:.0f}\\%")
    cosy = {r["i"]: np.cos(np.radians(r["yaw_true_deg"])) for r in load("results/camera_accuracy.jsonl")}   # shelf depth -> part axis
    for ru in ("voi", "hitunc"):              # first touch aimed at the box: more than 12 mm past the back edge of the body
        far = np.array([box[ru][i]["steps"][0]["touch_rel_mm"] / cosy[i] > box[ru][i]["body_mm"][1] + 12 for i in ids])
        fail = S(box, ru, 0) == 0; mac(f"Box{NAME[ru]}Fail", int(fail.sum())); mac(f"Box{NAME[ru]}FailFar", int((fail & far).sum()))
        mac(f"Box{NAME[ru]}Far", f"{far.mean() * 100:.0f}\\%"); mac(f"Box{NAME[ru]}SD", f"{np.median([box[ru][i]['steps'][0]['body_front_sd_mm'] for i in ids]):.1f}\\,mm")
    mac("BoxRandMovedMinBehind", f"{min(box['rand'][i]['steps'][0]['touch_rel_mm'] / cosy[i] - box['rand'][i]['body_mm'][1] for i in ids if box['rand'][i]['steps'][0]['touch_moved_total_mm'] > 2):.0f}\\,mm")
    J = (M(box, "voi", 0) <= 1) & (M(box, "hitunc", 0) <= 1)       # neither first touch moved the part by more than 1 mm
    mac("BoxStillN", int(J.sum())); mac("BoxStillOurs", pct(S(box, "voi", 0)[J].mean() * 100)); mac("BoxStillHitUnc", pct(S(box, "hitunc", 0)[J].mean() * 100))
    K = (M(box, "voi", 1) <= 2) & (M(box, "hitunc", 1) <= 2)
    mac("BoxStillTwoN", int(K.sum())); mac("BoxStillTwoOurs", pct(S(box, "voi", 1)[K].mean() * 100)); mac("BoxStillTwoHitUnc", pct(S(box, "hitunc", 1)[K].mean() * 100))
    mac("BoxHitUncMovedTwo", int((M(box, "hitunc", 1) > 2).sum())); mac("BoxRandMovedOne", int((M(box, "rand", 0) > 2).sum()))
    tab = ("\\begin{table}[t]\n\\caption{Grasp success on the two part types (240 layouts each, including those in which a touch moved the part).}\n\\label{tab:box}\n\\centering\n\\small\n"
           "\\begin{tabular}{@{}lcccc@{}}\n\\toprule\n & \\multicolumn{2}{c}{Basic part} & \\multicolumn{2}{c}{Part with a box} \\\\\nRule & 1 touch & 2 touches & 1 touch & 2 touches \\\\\n\\midrule\n"
           + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n\\end{table}\n")
    open(os.path.join(ROOT, "paper", "table_box.tex"), "w").write(tab)


def vlm(setting):
    R = load(f"{SETTINGS[setting]}/vlmcmp_*.jsonl")
    if not R:
        return
    A = np.array([r["notouch"]["success"] for r in R], float); B = np.array([r["touch"]["success"] for r in R], float)
    vis = np.array([r["vis"] for r in R])
    P = setting
    mac(f"{P}VlmN", len(R)); mac(f"{P}VlmNoTouch", pct(A.mean() * 100)); mac(f"{P}VlmTouch", pct(B.mean() * 100))
    mac(f"{P}VlmDiff", full(paired(B, A)))
    mac(f"{P}VlmTenNoTouch", f"{A[vis == 10].mean() * 100:.0f}\\%"); mac(f"{P}VlmTenTouch", f"{B[vis == 10].mean() * 100:.0f}\\%")


SD_STOP = 3.0   # mm: touch again while the spread of the body front edge is at least this (chosen on layouts 0-119 of the main comparison)


def spread_rule():
    """Stopping by the spread of the body front edge: chosen on layouts 0-119 (two touches at most), checked on 120-239,
    then on 120 new layouts (240-359) where Ours may touch up to four times."""
    by = tsel("Main")
    R = [by[i]["voi"] for i in sorted(by) if "voi" in by[i]]
    for name, rr in (("Fit", [r for r in R if r["i"] < 120]), ("Check", [r for r in R if 120 <= r["i"] < 240])):
        for lab, f in (("One", lambda r: False), ("Two", lambda r: True), ("Vis", lambda r: r["vis"] == 10),
                       ("P", lambda r: r["steps"][0]["p"] < 0.9), ("Sd", lambda r: r["steps"][0]["body_front_sd_mm"] >= SD_STOP)):
            t = [f(r) for r in rr]
            mac(f"Spread{name}{lab}", pct(np.mean([r["steps"][1 if x else 0]["success"] for r, x in zip(rr, t)]) * 100))
            mac(f"Spread{name}{lab}Touches", f"{1 + np.mean(t):.2f}")
    H = sorted(load("results/height_holdout/branch_[0-9].jsonl"), key=lambda r: r["i"])
    if not H:
        return
    mac("HoldN", len(H))
    def stop(r, kmax):
        for s in r["steps"][1:kmax + 1]:
            if s["body_front_sd_mm"] < SD_STOP or s["k"] == kmax:
                return s
    S = {}
    for lab, kk in (("A", 0), ("Bone", 1), ("Btwo", 2), ("Bthree", 3), ("Bfour", 4)):
        S[lab] = (np.array([r["steps"][kk]["success"] for r in H], float), np.full(len(H), kk))
    def stop_p(r, kmax):
        for s in r["steps"][1:kmax + 1]:
            if s["p"] >= 0.9 or s["k"] == kmax:
                return s
    for lab, kmax, fn in (("SdTwo", 2, stop), ("SdFour", 4, stop), ("PFour", 4, stop_p)):
        ch = [fn(r, kmax) for r in H]
        S[lab] = (np.array([c["success"] for c in ch], float), np.array([c["k"] for c in ch], float))
    vis = np.array([r["vis"] for r in H])
    for lab, (x, k) in S.items():
        mac(f"Hold{lab}", pct(x.mean() * 100)); mac(f"Hold{lab}Touches", f"{k.mean():.2f}")
        for v in VIS:
            mac(f"Hold{lab}Vis{int(v)}", f"{x[vis == v].mean() * 100:.0f}\\%")
    for a, b in (("SdFour", "Btwo"), ("SdFour", "Bone"), ("SdTwo", "Btwo"), ("SdFour", "Bfour"), ("SdFour", "PFour")):
        t = paired(S[a][0], S[b][0]); mac(f"HoldDiff{a}{b}", full(t))
    cell = lambda x, k: f"{pct(x)} ({k})"
    fit = {r["i"]: r for r in R if r["i"] < 120}; chk = {r["i"]: r for r in R if 120 <= r["i"] < 240}
    def two(rr, f):
        t = [f(r) for r in rr.values()]
        return cell(np.mean([r["steps"][1 if x else 0]["success"] for r, x in zip(rr.values(), t)]) * 100, f"{1 + np.mean(t):.2f}")
    rows = [("Always one touch", lambda r: False, "Bone"), ("Always two touches", lambda r: True, "Btwo"),
            ("Again while predicted success $<0.9$", lambda r: r["steps"][0]["p"] < 0.9, "PFour"),
            ("Again while front-edge spread $\\ge3$\\,mm", lambda r: r["steps"][0]["body_front_sd_mm"] >= SD_STOP, "SdFour")]
    body = "\n".join(f"{lab} & {two(fit, f)} & {two(chk, f)} & {cell(S[h][0].mean() * 100, f'{S[h][1].mean():.2f}')} \\\\" for lab, f, h in rows)
    tab = ("\\begin{table}[t]\n\\caption{Stopping rules for \\Ours{} with hit/no-hit touches: success (mean touches). The spread threshold was chosen on "
           "layouts 0--119 and checked on layouts 120--239 (at most two touches each) and on " + str(len(H)) + " additional layouts 240--359 (at most four). All rules here touch at least once, whereas C(0.9) in Table~\\ref{tab:count} may not touch at all.}\n"
           "\\label{tab:stop}\n\\centering\n\\footnotesize\n\\setlength{\\tabcolsep}{3pt}\n\\begin{tabular}{@{}p{0.34\\linewidth}ccc@{}}\n\\toprule\n"
           "Rule & 0--119 & 120--239 & 240--359 \\\\\n\\midrule\n" + body + "\n\\bottomrule\n\\end{tabular}\n\\end{table}\n")
    open(os.path.join(ROOT, "paper", "table_stop.tex"), "w").write(tab)
    ja = tab
    for a, b in (("Always one touch", "毎回1回"), ("Always two touches", "毎回2回"), ("Again while predicted success $<0.9$", "予測した成功確率が 0.9 未満なら続ける"),
                 ("Again while front-edge spread $\\ge3$\\,mm", "手前の縁のばらつきが 3\\,mm 以上なら続ける"), ("Rule & ", "規則 & "),
                 ("\\label{tab:stop}", "\\label{tab:stop}"), ):
        ja = ja.replace(a, b)
    ja = ja[:ja.index("\\caption{")] + ("\\caption{当たり／外れの触り方での \\Ours{} の止め方：成功率（平均の触った回数）。ばらつきの閾値は配置 0〜119 で決め、"
         "配置 120〜239（どちらも最大2回）と、追加の " + str(len(H)) + " 配置 240〜359（最大4回）で確かめた。ここの規則はどれも少なくとも1回触るが、表~\\ref{tab:count} の C(0.9) は1回も触らないことがある。}") + ja[ja.index("\n\\label"):]
    open(os.path.join(ROOT, "paper", "table_stop_ja.tex"), "w").write(ja)


def vlm_point():
    """Grasp points chosen by SmolVLM (no training) on the 120 trials of the VLM comparison, against the learned predictor."""
    T = {(r["i"], r["slot"]): r for r in load("results/vlmpoint_[0-9].jsonl")}
    C = {(r["i"], r["slot"]): r for r in load("results/height/vlmcmp_[0-9].jsonl")}
    if not T or not C:
        return
    keys = sorted(T)
    mac("VlmPtN", len(keys))
    files = {"SmallBasic": "vlmpoint_answers.jsonl", "LargeBasic": "vlmpoint_answers_SmolVLM-Instruct.jsonl",
             "SmallInformed": "vlmpoint_answers_SmolVLM-500M-Instruct_informed.jsonl", "LargeInformed": "vlmpoint_answers_SmolVLM-Instruct_informed.jsonl"}
    S = {}
    for k, f in files.items():
        A = {tuple(int(x) for x in r["img"][:-4].split("_")): r["letter"] for r in load(f"results/{f}")}
        S[k] = np.array([T[q]["success"]["ABCDEF".index(A[q])] if A.get(q) in tuple("ABCDEF") else False for q in keys], float)
        mac(f"VlmPt{k}", pct(S[k].mean() * 100))
    for j, L in enumerate("ABCDEF"):
        mac(f"VlmPtAlways{L}", f"{np.mean([T[q]['success'][j] for q in keys]) * 100:.0f}\\%")
    pred = np.array([C[q]["notouch"]["success"] for q in keys], float)
    mac("VlmPtPredVsLarge", full(paired(pred, S["LargeInformed"])))


def split_model():
    """Which choice needs the network: success model swapped separately for the touch point and the grasp point (main setting)."""
    d = SETTINGS["Main"]
    B = {}
    for f in ("tsel", "tselgeom", "tselgeomtouch", "tselgeomgrasp"):
        for r in load(f"{d}/{f}_[0-9].jsonl"):
            B.setdefault(r["rule"], {})[r["i"]] = r
    keys = {"voi": "NN", "geomtouch": "TN", "geomgrasp": "NT", "geom": "TT"}        # touch model, grasp model (N=network, T=distance rule)
    ids = sorted(set.intersection(*[set(B[k]) for k in keys]))
    S = {(v, k): np.array([B[r][i]["steps"][k]["success"] for i in ids], float) for r, v in keys.items() for k in (0, 1)}
    for (v, k), x in S.items():
        mac(f"Split{v}{('One', 'Two')[k]}", pct(x.mean() * 100))
    for name, a, b in (("GraspT", "TN", "TT"), ("GraspN", "NN", "NT"), ("TouchN", "NN", "TN"), ("TouchT", "NT", "TT")):
        mac(f"SplitD{name}Two", full(paired(S[a, 1], S[b, 1])))
    mac("SplitMinPOne", f"{min(paired(S[a, 0], S[b, 0])[5] for a in keys.values() for b in keys.values() if a < b):.2f}")


def pairs_table():
    """Paired comparisons behind Sec. VI-A (appendix table), from the macros made above."""
    M = dict(re.findall(r"^\\newcommand\{\\(\w+)\}\{(.*)\}$", "\n".join(MAC), re.M))
    pat = re.compile(r"^(.+) points \(95\\% CI \[(.+)\]; discordant (\d+) vs\.\\ (\d+); McNemar \$p(.+)\$\)$")
    R = [[("\\Ours{} $-$ \\Unc", 1, "MainDUncOne"), ("\\Ours{} $-$ \\Rand", 1, "MainDRandOne"), ("\\Ours{} $-$ \\HitUnc", 1, "MainDHitUncOne"),
          ("\\Ours{} $-$ \\HitUnc", 2, "MainDHitUncTwo"), ("\\HitUnc{} $-$ \\Unc", 1, "MainHitVsUnc")],
         [("\\Ours{} $-$ \\Fix", 1, "MainDFixOne"), ("\\Fix{} $-$ \\Unc", 1, "MainFixVsUnc")],
         [("\\Ours{} $-$ \\Geom", 1, "MainDGeomOne"), ("\\Ours{} $-$ \\Geom", 2, "MainDGeomTwo"), ("\\Geom{} $-$ \\Unc", 1, "MainGeomVsUnc")],
         [(("Grasp: net. $-$ rule (touch: rule)", "掴む：NN$-$距離*"), 2, "SplitDGraspTTwo"),
          (("Grasp: net. $-$ rule (touch: net.)", "掴む：NN$-$距離"), 2, "SplitDGraspNTwo"),
          (("Touch: net. $-$ rule (grasp: net.)", "触る：NN$-$距離"), 2, "SplitDTouchNTwo"),
          (("Touch: net. $-$ rule (grasp: rule)", "触る：NN$-$距離*"), 2, "SplitDTouchTTwo")],
         [("\\Ours{} $-$ \\HitUnc", 1, "BoxDHitUncOne"), ("\\Ours{} $-$ \\HitUnc", 2, "BoxDHitUncTwo"), ("\\Ours{} $-$ \\Unc", 1, "BoxDUncOne"), ("\\HitUnc{} $-$ \\Unc", 1, "BoxHitVsUnc")],
         [(("C(0.85) $-$ always one", "C(0.85) $-$ 毎回1回"), "--", "MainDiffFullCEightFiveBone"),
          (("Spread rule $-$ always two", "ばらつき $-$ 毎回2回"), "--", "HoldDiffSdFourBtwo"), (("Spread rule $-$ always one", "ばらつき $-$ 毎回1回"), "--", "HoldDiffSdFourBone")]]
    H = [("Basic part (Sec.~\\ref{sec:where})", "基本の部品（\\ref{sec:where} 節）"), None, None, None, ("Part with a box (Sec.~\\ref{sec:box})", "箱が付いた部品（\\ref{sec:box} 節）"), ("When to stop (Sec.~\\ref{sec:count})", "やめ方（\\ref{sec:count} 節）")]
    for ja in (0, 1):
        body = []
        for g, h in zip(R, H):
            rows = [f"\\multicolumn{{5}}{{@{{}}l}}{{\\emph{{{h[ja]}}}}} \\\\"] if h else []
            for n, k, key in g:
                d, c, w, l, p = pat.match(M[key]).groups()
                rows.append(f"{n if isinstance(n, str) else n[ja]} & {k} & {d} [{c}] & {w} / {l} & ${p.lstrip('=')}$ \\\\")
            body.append("\n".join(rows))
        cap = ("Paired comparisons behind Sec.~\\ref{sec:results} (240 layouts; 120 for when to stop): difference in success (points) with 95\\% bootstrap CI, number of layouts where only the first or only the second succeeded, and exact McNemar $p$. $k$: number of touches; net.: network; rule: distance rule.",
               "\\ref{sec:results} 節の比較の検定結果（240 配置。やめ方は 120 配置）：成功率の差（ポイント）と 95\\% 信頼区間、片方だけが成功した配置の数（前者 / 後者）、McNemar の正確検定の $p$ 値。NN を含む4行は、掴む点または触る点を選ぶモデルだけを入れ替えた比較（NN：ニューラルネット、距離：距離ルール）で、もう一方の点は NN、* では距離ルールで選ぶ。")[ja]
        head = ("Comparison & $k$ & Difference & Only one & $p$", "比較 & 回数 & 差 & 片方だけ & $p$")[ja]
        open(os.path.join(ROOT, "paper", "table_pairs" + ("_ja" if ja else "") + ".tex"), "w").write(
            f"\\begin{{table}}[t]\n\\caption{{{cap}}}\n\\label{{tab:pairs}}\n\\centering\n\\footnotesize\n\\setlength{{\\tabcolsep}}{{{1.8}pt}}\n\\begin{{tabular}}{{@{{}}lcccc@{{}}}}\n\\toprule\n{head} \\\\\n\\midrule\n"
            + "\n\\midrule\n".join(body) + "\n\\bottomrule\n\\end{tabular}\n\\end{table}\n")


if __name__ == "__main__":
    for s in ("Main", "Rich"):
        by, ids, rules = touch_rules(s)
        if s == "Main" and len(rules) == 5:
            rules_table(by, ids)
        branch(s)
        vlm(s)
    obs_table()
    box_part()
    spread_rule()
    vlm_point()
    split_model()
    # Japanese copies of the paired-difference macros (\\XxxJa), for main_ja.tex
    pat = re.compile(r"^\\newcommand\{\\(\w+)\}\{(.+) points \(95\\% CI \[(.+)\]; discordant (\d+) vs\.\\ (\d+); McNemar (.+)\)\}$")
    for line in list(MAC):
        m = pat.match(line)
        if m:
            n, d, c, w, l, pv = m.groups()
            MAC.append(f"\\newcommand{{\\{n}Ja}}{{{d} ポイント（95\\% 信頼区間 [{c}]、片方だけ成功 {w} 対 {l}、McNemar {pv}）}}")
            MAC.append(f"\\newcommand{{\\{n}Pt}}{{{d.lstrip('+').replace('$-$', '')}}}")      # size of the difference only, for the text
    pairs_table()
    # accuracy of the camera initialization on the 240 layouts of the main comparison (tools/camera_accuracy.py)
    C = load("results/camera_accuracy.jsonl")
    if C:
        y = np.array([r["yaw_particles_err_deg"] for r in C]); f = np.array([r["front_err_mm"] for r in C])
        mac("CamN", len(C)); mac("CamYawMean", f"{y.mean():.1f}$^\\circ$"); mac("CamYawPNinetyFive", f"{np.percentile(y, 95):.1f}$^\\circ$")
        big = sorted(r["i"] for r in C if r["yaw_particles_err_deg"] > 6)       # layouts with a part-yaw error above 6 degrees
        V = tsel("Main"); mac("CamBigN", len(big))
        for k, kn in ((0, "One"), (1, "Two")):
            mac(f"CamBigOurs{kn}", int(sum(V[i]["voi"]["steps"][k]["success"] for i in big)))
        Y = load("results/yaw_noise.jsonl")          # same layouts with the simulated camera noise switched off (tools/yaw_noise.py)
        mac("CamYawNoisy", f"{np.mean([abs(r['both']) for r in Y]):.1f}$^\\circ$"); mac("CamYawClean", f"{np.mean([abs(r['none']) for r in Y]):.1f}$^\\circ$")
        mac("CamYawMax", f"{y.max():.1f}$^\\circ$"); mac("CamFrontMean", f"{f.mean():.1f}\\,mm"); mac("CamFrontPNinetyFive", f"{np.percentile(f, 95):.1f}\\,mm")
    open(os.path.join(ROOT, "paper", "numbers.tex"), "w").write("% generated by paper/make_numbers.py; do not edit by hand\n" + "\n".join(MAC) + "\n")
    print(len(MAC), "macros")
