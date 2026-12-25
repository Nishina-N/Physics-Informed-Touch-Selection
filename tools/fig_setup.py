"""実験条件の図（論文の図1）を作る：(a) 横から見た全体、(b) 部品のまわりの拡大、(c) 頭部カメラの画像、(d) 天板の下で触っている所。
使い方（リポジトリの直下で。1つの試行を動かすので1〜2分かかる）:
  MUJOCO_GL=egl OBS_MODE=2 OBS_HEIGHT=5.5 OBS_NOISE=1 RESULTS_DIR=results/height uv run python tools/fig_setup.py
どの場面も実験と同じシミュレーションの状態を描く。机の端に退避させてある使わない立方体と床は描かず、影は付けない。"""
import os, sys
os.environ.setdefault("MUJOCO_GL", "egl")
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."); sys.path.insert(0, ROOT); os.chdir(ROOT)
import numpy as np, mujoco
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import shelf as S, build_scene as bs, view_trial as V

FL, LB, VIS = 0.020, 0.016, 0.010
INK, RAY, DIM = "#1b1f24", "#c4312f", "#134a8e"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 6.5, "pdf.fonttype": 42})


def ortho(m, d, center, height, w, h, keep=None):
    """右側（ロボットの右手側）から水平に見た平行投影の画像。背景は白。center=(x, z)、height は写る高さ[m]。"""
    m.vis.global_.offwidth, m.vis.global_.offheight = max(w, 1600), max(h, 1200)
    m.vis.global_.orthographic, m.vis.global_.fovy = 1, height
    m.light_castshadow[:] = 0
    m.vis.headlight.ambient[:], m.vis.headlight.diffuse[:], m.vis.headlight.specular[:] = .62, .50, 0
    m.light_diffuse[:], m.light_specular[:] = .12, 0
    m.geom_rgba[m.geom('board').id] = [.34, .37, .44, 1]
    cam = mujoco.MjvCamera(); cam.lookat[:] = [center[0], -.25, center[1]]; cam.distance, cam.azimuth, cam.elevation = 2, 90, 0
    r = mujoco.Renderer(m, h, w); r.update_scene(d, cam)
    r.scene.flags[mujoco.mjtRndFlag.mjRND_SKYBOX] = 0
    spare = hide(m, r.scene)
    img = r.render().copy(); r.enable_segmentation_rendering(); r.update_scene(d, cam)
    seg = r.render(); r.close()
    bad = (seg[..., 1] != mujoco.mjtObj.mjOBJ_GEOM) | np.isin(seg[..., 0], spare)
    img[bad] = 255
    return img


def hide(m, scene):
    """使わない立方体（青）と床を消す。消した形状の番号を返す。"""
    ids = [g for g in range(m.ngeom) if m.geom_type[g] == mujoco.mjtGeom.mjGEOM_PLANE or m.geom_rgba[g][2] > 0.8 and m.geom_rgba[g][0] < 0.5]
    for i in range(scene.ngeom):
        if scene.geoms[i].objtype == mujoco.mjtObj.mjOBJ_GEOM and scene.geoms[i].objid in ids:
            scene.geoms[i].rgba[3] = 0
    return ids


def show(ax, img, center, height):
    w = height * img.shape[1] / img.shape[0]; x, z = center
    ax.imshow(img, extent=[x - w / 2, x + w / 2, z - height / 2, z + height / 2], interpolation="lanczos")
    ax.set_xlim(x - w / 2, x + w / 2); ax.set_ylim(z - height / 2, z + height / 2)


def dim(ax, p, q, text, off=(0, 0), **k):
    ax.annotate("", p, q, arrowprops=dict(arrowstyle="<->", color=DIM, lw=.8, shrinkA=0, shrinkB=0, mutation_scale=5))
    ax.text((p[0] + q[0]) / 2 + off[0], (p[1] + q[1]) / 2 + off[1], text, color=DIM, **{"ha": "center", "va": "center", **k})


def touch_state():
    """配置56で Ours が1回目に触る間の、中指の先が最も低い瞬間の状態を返す。"""
    best = [9, None, None]
    def caption(self, img, head=None, close=None):
        z = float(self.s._middle_tip()[2])
        if "touch" in self.text.split("\n")[-1] and z < best[0]:
            best[:] = [z, self.s.d.qpos.copy(), self.s.m]
        return close
    V.Show.caption = caption
    V.run(56, "voi", 1, video="/tmp/_setup.mp4")
    return best[2], best[1]


s = S.ShelfSim(0.020, visible=VIS, part=(FL, LB)); m, d = s.m, s.d
xf, zt = S.X_FRONT, bs.TABLE_TOP_Z
cam = d.cam_xpos[m.camera("head_cam").id].copy(); bid = m.geom("board").id
bx = d.geom_xpos[bid][0] - m.geom_size[bid][0]; bz = zt + bs.SHELF_H
ray = lambda z: cam[0] + (bx - cam[0]) * (cam[2] - z) / (cam[2] - bz)       # 視線（カメラと天板の前端の下の角を通る）が高さ z に届く x

m.light_castshadow[:] = 0
r = mujoco.Renderer(m, 480, 640); r.update_scene(d, "head_cam"); hide(m, r.scene); head = r.render().copy(); r.close()

fig, axes = plt.subplots(1, 4, figsize=(7.16, 1.72), gridspec_kw=dict(width_ratios=[1, 1, 1, 1], wspace=.05))
# (a)
ax = axes[0]; c, h = (.31, 1.07), .72; show(ax, ortho(m, d, c, h, 1200, 1080), c, h)
ax.plot([cam[0], ray(zt)], [cam[2], zt], color=RAY, lw=.9, ls=(0, (4, 2)))
ax.plot(*cam[[0, 2]], "o", ms=3, color=RAY)
ax.text(.02, 1.385, "head camera", color=RAY, ha="left", va="center"); ax.plot([.07, cam[0]], [1.37, cam[2]], color=RAY, lw=.5)
ax.text(bx + .18, bz + .045, "shelf board", ha="center"); ax.text(.47, .755, "table", ha="center")
ax.annotate("part", (xf + .03, zt + .02), (xf + .065, zt + .05), arrowprops=dict(arrowstyle="-", lw=.5, color=INK), va="center")
dim(ax, (.62, zt), (.62, bz), "20 cm", (-.075, 0))
# (b)
ax = axes[1]; c, h = (xf + .0165, zt + .0125), .0530; show(ax, ortho(m, d, c, h, 1200, 1080), c, h)
X = np.array([ray(zt + .040), ray(zt)]); right = c[0] + .033
ax.fill([X[0], X[1], right, right], [zt + .040, zt, zt, zt + .040], color="#4a5568", alpha=.33, lw=0)
ax.plot(X, [zt + .040, zt], color=RAY, lw=.9, ls=(0, (4, 2)))
ax.text(xf + .032, zt + .0320, "hidden by\nthe board", ha="center", va="center"); ax.text(xf - .0072, zt + .0205, "line of\nsight", color=RAY, ha="center", va="center")
yb = zt - .0035
dim(ax, (xf, yb), (xf + FL, yb), r"$\ell_f$", (0, -.0035)); dim(ax, (xf + FL, yb), (xf + FL + LB, yb), r"$\ell_b$", (0, -.0035))
dim(ax, (xf, zt + .0055), (xf + VIS, zt + .0055), r"$v$", (-.0015, .0026))
ax.text(xf + FL + LB / 2, zt + .010, "body", ha="center", va="center"); ax.annotate("flange", (xf + .002, zt + .002), (xf - .0075, zt + .0075), ha="center", arrowprops=dict(arrowstyle="-", lw=.5, color=INK))
# (c)
ax = axes[2]; ax.imshow(head[:, 60:593]); ax.set_xlim(-.5, 532.5); ax.set_ylim(479.5, -.5)
import perception as P
u, v = P.HeadCam(m, d).project([[xf + .005, -.25, zt + .002]])[0]
q = head[int(v) - 14:int(v) + 15, int(u) - 22:int(u) + 23]
ins = ax.inset_axes([.02, .03, .47, .336]); ins.imshow(q, interpolation="nearest"); ins.set_xticks([]); ins.set_yticks([])
for sp in ins.spines.values(): sp.set_color(RAY); sp.set_linewidth(1)
ax.add_patch(plt.Rectangle((u - 60 - 22, v - 14), 44, 28, fill=False, ec=RAY, lw=1))
ax.text(330, 150, "shelf board", ha="center", color=INK)
# (d)
mt, qp = touch_state(); dt = mujoco.MjData(mt); dt.qpos[:] = qp; mujoco.mj_forward(mt, dt)
ax = axes[3]; c, h = (.31, .905), .26; show(ax, ortho(mt, dt, c, h, 1200, 1080), c, h)
ax.text(.39, bz + .022, "shelf board", ha="center")
for ax, t in zip(axes, ("(a) Side view", "(b) Close-up of the part", "(c) Head-camera image", "(d) Touch under the board")):
    ax.set_xticks([]); ax.set_yticks([]); ax.set_title(t, fontsize=7.5, loc="left", pad=3, fontweight="bold", color=INK)
    for sp in ax.spines.values(): sp.set_color("#b8bec6"); sp.set_linewidth(.6)
fig.subplots_adjust(left=.003, right=.997, bottom=.005, top=.91)
fig.savefig("paper/figures/setup.png", dpi=400); print("保存: paper/figures/setup.png")
