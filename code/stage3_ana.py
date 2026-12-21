"""Stage 3 analysis: n = 7/8 (U=-4) stiffness per (Lx, Ly, beta), replica mean and median; also 4x4 n=1/2 (stage3c).
Usage: python code/stage3_ana.py  -> table, data/stage3/stage3.json"""
import glob, json, os, re, sys
import numpy as np
sys.path.insert(0, os.path.dirname(__file__))
from smoqy_read import observables  # noqa: E402

rows = {}
for f in sorted(glob.glob("data/stage3/ahm_*") + glob.glob("data/stage3c/ahm_*")):
    m = re.search(r"_n([\d.]+)_L(\d+)x(\d+)_b([\d.]+)_", f)
    try:
        o = observables(f)
    except Exception as e:  # unfinished / missing
        print("skip", f, e); continue
    key = (float(m[1]), int(m[2]), int(m[3]), float(m[4]))
    rows.setdefault(key, []).append(o)
out = []
print(" n     L      beta    T      <n>      rho_s0_x (mean+-err) [median]   rho_s0_y        2T/pi   kin_x/4  R")
for k in sorted(rows):
    os_ = rows[k]; R = len(os_)
    def agg(name):
        v = np.array([o[name][0] for o in os_ if name in o]); e = np.array([o[name][1] for o in os_ if name in o])
        if len(v) == 0: return None
        err = v.std(ddof=1) / np.sqrt(len(v)) if len(v) > 1 else e[0]
        return float(v.mean()), float(max(err, np.sqrt((e ** 2).sum()) / len(v))), float(np.median(v))
    rx, ry = agg("rho_s0"), agg("rho_s0_y"); nn = agg("n"); kx = agg("kin_x")
    T = 1 / k[3]
    print(f"{k[0]:.3f} {k[1]:2d}x{k[2]:<2d} {k[3]:6.2f} {T:.4f}  {nn[0]:.4f}  {rx[0]:.4f}({rx[1]:.4f}) [{rx[2]:.4f}]"
          f"   {ry[0]:.4f}({ry[1]:.4f})   {2 * T / np.pi:.4f}  {kx[0] / 4:.4f}  {R}")
    out.append(dict(n=k[0], Lx=k[1], Ly=k[2], beta=k[3], T=T, dens=nn[0], rho_x=rx, rho_y=ry, kin_x=kx[0], R=R))
json.dump(out, open("data/stage3/stage3.json", "w"), indent=1)
