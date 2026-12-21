"""部品の向きの推定誤差の要因を、カメラのノイズを1つずつ外して測る（主な比較と同じ配置・同じ乱数の種）。
使い方（リポジトリの直下で）: python tools/yaw_noise.py 0 30（メモリのため 30 配置ずつ、240 まで）→ results/yaw_noise.jsonl
both=論文の設定、depth_only=深度のノイズだけ、mask_only=領域の境界のノイズだけ、none=なし。
値は深度から求めた向き − 真の向き [度]（画像との照合の前）。"""
import sys,os,json,gc
sys.path.insert(0,os.path.join(os.path.dirname(__file__),".."))
import numpy as np, shelf as S, perception as P, run_branch as RB
B0=P.BASELINE
with open('results/yaw_noise.jsonl','a') as f:
  for i in range(int(sys.argv[1]),int(sys.argv[2])):
    lay=RB.layout(i)
    s=S.ShelfSim(RB.W,visible=lay['vis'],part=(lay['fl'],lay['L']),dxy=(0,lay['dy']),yaw_deg=lay['yaw']); RB.apply_phys(s,lay)
    R=s.d.body(s.cube).xmat.reshape(3,3); yaw=np.arctan2(R[1,0],R[0,0]); o=dict(i=i,vis=lay['vis']*1000,yaw=float(np.degrees(yaw)))
    for n,dn,mn in (('both',1,1),('depth_only',1,0),('mask_only',0,1),('none',0,0)):
        P.BASELINE=B0 if dn else 1e12; P.MASK_NOISE=bool(mn)
        rng=np.random.default_rng(5000+i)
        cam,dep,cm,tm,oc=P.observe(s.m,s.d,s.cube,rng); _,zt=P.estimate_size(cam,dep,cm,tm)
        y=P.yaw_from_depth(cam,dep,cm,zt); o[n]=None if y is None else float(np.degrees(y-yaw))
        if n=='both':
            z=float(np.median(dep[cm])); o.update(z=z,sig_mm=z*z*.08/(cam.f*B0)*1000,px_mm=z/cam.f*1000)
    f.write(json.dumps(o)+'\n'); f.flush(); del s; gc.collect()
