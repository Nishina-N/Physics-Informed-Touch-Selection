"""2種類の部品の図（論文の図2）を作る：(a) 基本の部品、(b) 箱が付いた部品、(c) 頭部カメラから見た画像。
使い方（リポジトリの直下で）: MUJOCO_GL=egl uv run python tools/fig_parts.py
寸法は実験の範囲（フランジ 10〜30mm、本体 12〜20mm、本体と箱の間の板 25〜45mm、箱の長さ 10〜30mm、幅 60mm・高さ 20mm）から選んだ3例。
(c) は、この6つの部品を実験と同じ棚に置いて撮った画像が、どれも同じになることを確かめてから、1枚だけ載せる。"""
import os, sys
os.environ.setdefault("MUJOCO_GL", "egl")
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."); sys.path.insert(0, ROOT); os.chdir(ROOT)
import numpy as np, mujoco
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import shelf as S, build_scene as bs, perception as P

VIS = 0.010
EX = [(.012, .020, .027, .012), (.020, .016, .035, .020), (.028, .012, .043, .028)]      # フランジ、本体、板、箱の長さ[m]
INK, RAY = "#1b1f24", "#c4312f"
ORANGE, BLUE = "1 .56 .2 1", ".42 .56 .8 1"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 6.5})
WPX, HPX, FOVY = 1500, 900, 20


def scene(box, dy, look, dist, az=28, el=-36):
    """3つの部品を、手前の面をそろえて並べて撮る。画像と、世界座標を画素に移す関数を返す。"""
    g = lambda a, c, y, w, h, col: f'<geom type="box" pos="{(a + c) / 2} {y} {h / 2}" size="{(c - a) / 2} {w / 2} {h / 2}" rgba="{col}"/>'
    s = ""
    for k, (f, b, gap, bx) in enumerate(EX):
        y = (1 - k) * dy; e = f + b
        s += g(0, f, y, .02, .004, ORANGE) + g(f, e, y, .02, .02, ORANGE)
        if box:
            s += g(e, e + gap, y, .02, .004, ORANGE) + g(e + gap, e + gap + bx, y, .06, .02, BLUE)
    m = mujoco.MjModel.from_xml_string(f'''<mujoco><visual><global offwidth="{WPX}" offheight="{HPX}" fovy="{FOVY}"/><quality shadowsize="8192" offsamples="8"/>
<headlight ambient=".55 .55 .55" diffuse=".35 .35 .35" specular="0 0 0"/><map znear="0.01"/></visual><worldbody>
<light pos="-.3 .35 .8" dir=".3 -.35 -.8" diffuse=".35 .35 .35" specular="0 0 0"/><geom type="plane" size="2 2 .1" rgba="1 1 1 1"/>{s}</worldbody></mujoco>''')
    d = mujoco.MjData(m); mujoco.mj_forward(m, d)
    c = mujoco.MjvCamera(); c.lookat = look; c.distance, c.azimuth, c.elevation = dist, az, el
    r = mujoco.Renderer(m, HPX, WPX); r.update_scene(d, c); img = r.render().copy(); r.close()
    A, E = np.radians(az), np.radians(el); fw = np.array([np.cos(E) * np.cos(A), np.cos(E) * np.sin(A), np.sin(E)])
    rt = np.cross(fw, [0, 0, 1.]); rt /= np.linalg.norm(rt); up = np.cross(rt, fw); pos = np.array(look) - dist * fw; f = HPX / 2 / np.tan(np.radians(FOVY) / 2)
    def px(*p):
        v = np.array(p) - pos; z = v @ fw
        return WPX / 2 + f * (v @ rt) / z, HPX / 2 - f * (v @ up) / z
    return img, px


def head_view(ex, box):
    f, b, gap, bx = ex
    s = S.ShelfSim(.020, visible=VIS, part=(f, b) + ((gap, bx) if box else ())); m, d = s.m, s.d
    m.light_castshadow[:] = 0
    r = mujoco.Renderer(m, 480, 640); r.update_scene(d, "head_cam"); im = r.render().copy(); r.close()
    u, v = P.HeadCam(m, d).project([np.array([S.X_FRONT + .005, d.body(s.cube).xpos[1], bs.TABLE_TOP_Z + .004])])[0]
    return im, u, v


H = [head_view(e, b) for b in (False, True) for e in EX]
u, v = H[0][1:]; x0, y0 = int(u) - 23, int(v) - 25; crop = [h[0][y0:y0 + 42, x0:x0 + 49].astype(int) for h in H]
print("頭部カメラの画像の差（1つ目との最大の差、違う画素の数）:", [(int(abs(c - crop[0]).max()), int((abs(c - crop[0]).max(-1) > 0).sum())) for c in crop], "全体:", [int((abs(h[0].astype(int) - H[0][0].astype(int)).max(-1) > 8).sum()) for h in H])

fig, ax = plt.subplots(1, 3, figsize=(7.16, 1.78), gridspec_kw=dict(width_ratios=[1.5, 1.5, 1.05], wspace=.04, left=.004, right=.996, top=.9, bottom=.015))
for a, box, dy, look, dist in ((ax[0], 0, .044, [.023, -.004, .008], .285), (ax[1], 1, .071, [.055, -.003, .008], .485)):
    img, px = scene(box, dy, look, dist); a.imshow(img, interpolation="lanczos")
    # 天板に隠れる境目（見える長さ 10mm）：部品ごとに、フランジの上面と側面に引く
    for k in range(3):
        y = (1 - k) * dy; L = [px(VIS, y + .0101, .0042), px(VIS, y - .0101, .0042), px(VIS, y - .0101, 0)]
        a.plot(*zip(*L), color=RAY, lw=1.3)
    f, b, gap, bx = EX[1]; g0, b0 = EX[2][:2]
    lab = lambda t, p, off, col=INK, **k: a.annotate(t, p, (p[0] + off[0], p[1] + off[1]), fontsize=6.5, color=col, ha=k.get("ha", "center"), va=k.get("va", "center"), arrowprops=dict(arrowstyle="-", color=col, lw=.7, shrinkA=1, shrinkB=0))
    if box:
        lab("box: too wide\nto pinch", px(EX[2][0] + EX[2][1] + EX[2][2] + .014, -dy, .02), (90, -190)); lab("body", px(g0 + .006, -dy + .004, .02), (-150, -50))
    else:
        lab("body: can be\npinched", px(g0 + .006, -dy, .02), (110, -170)); lab("flange", px(.004, -dy + .004, .004), (-190, 60))
        lab("hidden from the camera\nbeyond this line", px(VIS, dy - .0101, 0), (-50, 270), RAY)
    a.set_title("(b) Part with a box" if box else "(a) Basic part", loc="left", fontsize=7.5, fontweight="bold", pad=3)
c = ax[2]; im = H[0][0][y0:y0 + 42, x0:x0 + 49]; c.imshow(im, interpolation="nearest", aspect="equal"); c.set_title("(c) Camera view of all six", loc="left", fontsize=7.5, fontweight="bold", pad=3)
c.text(24, 16, "shelf board", color="white", fontsize=6.5, ha="center", va="center"); c.text(24, 37, "front of the flange", color=INK, fontsize=6.5, ha="center", va="center")
for a in ax: a.set_xticks([]); a.set_yticks([]); [s.set_color("#b9bec6") for s in a.spines.values()]
fig.savefig("paper/figures/parts.png", dpi=400); print("保存: paper/figures/parts.png")
