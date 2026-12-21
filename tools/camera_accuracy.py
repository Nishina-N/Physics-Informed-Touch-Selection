"""カメラによる初期化の精度を、主な比較と同じ配置で測る（論文 Sec. Initialization の数字）。
使い方（リポジトリの直下で）: python tools/camera_accuracy.py 0 240（メモリが足りなければ 40 配置ずつに分けて実行する） → results/camera_accuracy.jsonl
run_touchsel.trial と同じ乱数の種（5000 + i）で観測と粒子の初期化を行い、真の値と比べる。
  yaw_err_deg：深度から推定した向きの誤差、yaw_particles_err_deg：画像との照合の後の粒子の平均の向きの誤差、front_err_mm：粒子の平均の手前の面の中心と真の中心の距離"""
import sys, os, json, gc
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import shelf as S, perception as P, run_branch as RB


def measure(i):
    lay = RB.layout(i); rng = np.random.default_rng(5000 + i)
    s = S.ShelfSim(RB.W, visible=lay["vis"], part=(lay["fl"], lay["L"]), dxy=(0, lay["dy"]), yaw_deg=lay["yaw"])
    RB.apply_phys(s, lay)
    m, d = s.m, s.d
    cam, dep, cm, tm, occl = P.observe(m, d, s.cube, rng)
    _, ztab = P.estimate_size(cam, dep, cm, tm)
    yaw0 = P.yaw_from_depth(cam, dep, cm, ztab)
    est, _ = P.init_particles_part(cam, cm, occl, RB.W, ztab, rng, (S.X_FRONT, S.Y0), RB.FL_R, RB.L_R, yaw0=yaw0)
    R = d.body(s.cube).xmat.reshape(3, 3); yaw = np.arctan2(R[1, 0], R[0, 0])
    front = d.body(s.cube).xpos + R @ np.array([-(lay["fl"] + lay["L"] / 2), 0, 0])
    out = dict(i=i, vis=lay["vis"] * 1000, yaw_true_deg=float(np.degrees(yaw)),
                yaw_err_deg=None if yaw0 is None else float(abs(np.degrees(yaw0 - yaw))),
                yaw_particles_err_deg=float(abs(np.degrees(est[:, 2].mean() - yaw))),
                front_err_mm=float(np.hypot(est[:, 0].mean() - front[0], est[:, 1].mean() - front[1]) * 1000))
    del s; gc.collect()
    return out


if __name__ == "__main__":
    a, b = int(sys.argv[1]), int(sys.argv[2])
    fn = "results/camera_accuracy.jsonl"
    done = {json.loads(l)["i"] for l in open(fn)} if os.path.exists(fn) else set()
    with open(fn, "a") as f:
        for i in range(a, b):
            if i not in done:
                f.write(json.dumps(measure(i)) + "\n"); f.flush()
