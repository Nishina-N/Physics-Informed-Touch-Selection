"""触る位置と、触ったときの指先の高さ・結果の関係を調べる（形が既知の部品を軸に沿って2mmおきに触る）。
実機で4通りの結果を見分ける手がかりの確認用。使い方: python tools/touch_sweep.py > results/touch_sweep.jsonl
"""
import sys, json, numpy as np
sys.path.insert(0, ".")  # リポジトリの直下で実行
import shelf as S
fl, lb = 0.020, 0.016
out = []
for a_mm in range(-2, 58, 2):
    s = S.ShelfSim(0.020, visible=0.015, part=(fl, lb))
    r = s.touch([S.X_FRONT + a_mm / 1000, s.c0[1]])
    out.append(dict(a=a_mm, df=a_mm - fl * 1000, db=a_mm - (fl + lb) * 1000, obs=r["obs"], tip_z=round(r["tip_z_mm"], 1),
                    hit_z=None if r["hit_z_mm"] is None else round(r["hit_z_mm"], 1), tipd=None if r["tip_dist_mm"] is None else round(r["tip_dist_mm"], 1)))
    print(json.dumps(out[-1]), flush=True)
