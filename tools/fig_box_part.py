"""箱が付いた部品の図を作る。使い方（リポジトリの直下で）: MUJOCO_GL=egl python tools/fig_box_part.py
寸法は実験と同じ範囲（本体の後ろの板 25〜45mm、箱の長さ 10〜30mm、箱の幅 60mm・高さ 20mm）から選んだ3例。"""
import os
os.environ.setdefault("MUJOCO_GL", "egl")
import mujoco
from PIL import Image

OUT = os.path.join(os.path.dirname(__file__), "..", "paper", "figures", "box_part.png")
W, H = 1600, 760
ORANGE, BLUE = "0.95 0.55 0.15 1", "0.35 0.5 0.75 1"


def part(y, f, b, gap, box):
    def g(a, c, w, h, col):
        return f'<geom type="box" pos="{(a + c) / 2} {y} {h / 2}" size="{(c - a) / 2} {w / 2} {h / 2}" rgba="{col}"/>'
    e = f + b
    return g(0, f, .02, .004, ORANGE) + g(f, e, .02, .02, ORANGE) + g(e, e + gap, .02, .004, ORANGE) + g(e + gap, e + gap + box, .06, .02, BLUE)


geoms = part(.075, .012, .013, .027, .012) + part(0, .020, .016, .035, .020) + part(-.075, .028, .020, .043, .028)
m = mujoco.MjModel.from_xml_string(f'''<mujoco><visual><global offwidth="{W}" offheight="{H}" fovy="30"/><quality shadowsize="4096" offsamples="8"/>
<headlight ambient=".5 .5 .5" diffuse=".45 .45 .45" specular="0 0 0"/><map znear="0.01"/></visual><worldbody>
<light pos="-.2 -.3 .6" dir=".3 .4 -1" diffuse=".4 .4 .4"/><geom type="plane" size="2 2 .1" rgba=".95 .94 .92 1"/>{geoms}</worldbody></mujoco>''')
d = mujoco.MjData(m); mujoco.mj_forward(m, d)
c = mujoco.MjvCamera(); c.lookat = [.05, 0, .005]; c.distance, c.azimuth, c.elevation = .34, 35, -38
r = mujoco.Renderer(m, H, W); r.update_scene(d, c)
Image.fromarray(r.render()).save(OUT); print("保存:", OUT)
