"""Transverse against uniform stiffness of the paired Xu-point state on 24x6 (current along y, q = 2pi/24) from blocks on several machines, and of the unpaired
state; comparison with 12x12 (data/nqs/vtrans, v3060t). Mean field for a fully superfluid state at the PBC/APBC points: 0.25 (12x12), 0.44 (24x6).
Usage: python code/elong_ana.py [LY=6]     (8: 24x8, the same four points, mean field 0.44)"""
import json, glob, os, re, sys, collections
import numpy as np
os.chdir(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
B = collections.defaultdict(list); Ly = sys.argv[1] if len(sys.argv) > 1 else "6"; S = f"24x{Ly}"
for f in glob.glob(f"data/nqs/box_elong/el*{S}*.json") + glob.glob(f"data/nqs/v3060[cd]/run/el*{S}*.json"):
    j = json.load(open(f)); B[(j["tsx"], j["tsy"])].append((j["rho_T_y_m1"], j["drho_T_y_m1"], j["rho_a_y"], j["drho_a_y"], j["sign"]))
def comb(v):   # blocks of equal length: plain mean, error from the blocks' own errors
    v = np.array(v); n = len(v); return v[:, 0].mean(), np.sqrt((v[:, 1] ** 2).sum()) / n, v[:, 2].mean(), np.sqrt((v[:, 3] ** 2).sum()) / n
def drop(D, name):   # rule fixed 23.12.2026, 12:15 (for both methods): a block whose error of rho_T exceeds 3 x the median of its method is dominated by an outlier (weight ~ 0) and left out
    if not D: return
    med = np.median([b[1] for v in D.values() for b in v])
    for k in list(D):
        for b in [b for b in D[k] if b[1] > 3 * med]: D[k].remove(b); print(f"left out ({name}, outlier): {S} {k} rho_T {b[0]:+.4f}({b[1]:.4f}), median error {med:.4f}")
        if not D[k]: del D[k]
drop(B, "projected")
P = []
for k in sorted(B): r = comb(B[k]); P.append(r); print(f"paired {S} {k}: {len(B[k])} blocks  rho_T {r[0]:+.4f}({r[1]:.4f})  rho {r[2]:.4f}({r[3]:.4f})  <s> {np.mean([b[4] for b in B[k]]):.3f}")
if P:
    p = np.array(P); n = len(p); t, dt, u, du = p[:, 0].mean(), np.sqrt((p[:, 1] ** 2).sum()) / n, p[:, 2].mean(), np.sqrt((p[:, 3] ** 2).sum()) / n
    print(f"PAIRED {S}, mean of {n} boundary conditions: rho_T {t:+.4f}({dt:.4f})  rho {u:.4f}({du:.4f})  visible fraction {t / u:.2f}({np.hypot(dt / u, t * du / u ** 2):.2f})   [with rho = 0.061 of 12x12: {t / .061:.2f}({dt / .061:.2f})]")
G = collections.defaultdict(list)   # the same state measured without number projection (code/runs/box/gc_rho.sh)
for f in glob.glob(f"data/nqs/box_gc/gr_{S}*.json") + glob.glob(f"data/nqs/v3060[cd]/run/gr_{S}*.json"):
    j = json.load(open(f)); G[(j["tsx"], j["tsy"])].append((j["rho_T_y_m1"], j["drho_T_y_m1"], j["rho_a_y"], j["drho_a_y"], j["sign"], j["N"]))
drop(G, "no projection")
Q = []
for k in sorted(G): r = comb([b[:4] for b in G[k]]); Q.append(r); print(f"no projection {S} {k}: {len(G[k])} blocks  rho_T {r[0]:+.4f}({r[1]:.4f})  rho {r[2]:.4f}({r[3]:.4f})  <s> {np.mean([b[4] for b in G[k]]):.3f}  <N> {np.mean([b[5] for b in G[k]]):.2f}")
if Q:
    q = np.array(Q); n = len(q); t, dt, u, du = q[:, 0].mean(), np.sqrt((q[:, 1] ** 2).sum()) / n, q[:, 2].mean(), np.sqrt((q[:, 3] ** 2).sum()) / n
    print(f"PAIRED {S} WITHOUT PROJECTION, mean of {n} boundary conditions: rho_T {t:+.4f}({dt:.4f})  rho {u:.4f}({du:.4f})  visible fraction {t / u:.2f}({np.hypot(dt / u, t * du / u ** 2):.2f})")
    c = [k for k in sorted(G) if k in B]; d = np.array([(comb(G[k])[0] - comb(B[k])[0], np.hypot(comb(G[k])[1], comb(B[k])[1]), comb(G[k])[2] - comb(B[k])[2], np.hypot(comb(G[k])[3], comb(B[k])[3])) for k in c])
    e1 = lambda D, i: np.sqrt(np.mean([b[i] ** 2 for k in c for b in D[k]]))
    print(f"   difference to the projected runs at {len(c)} common points: rho_T {d[:, 0].mean():+.4f}({np.sqrt((d[:, 1] ** 2).sum()) / len(c):.4f})  rho {d[:, 2].mean():+.4f}({np.sqrt((d[:, 3] ** 2).sum()) / len(c):.4f});  error per block projected / not: rho_T {e1(B, 1):.4f} / {e1(G, 1):.4f}, rho {e1(B, 3):.4f} / {e1(G, 3):.4f}")
U = [json.load(open(f)) for f in glob.glob(f"data/nqs/v3060c/run/en_{S}*.json")]
if U:
    t = np.array([j["rho_T_y_m1"] for j in U]); u = np.array([j["rho_a_y"] for j in U]); se = lambda x: x.std(ddof=1) / len(x) ** .5 if len(x) > 1 else np.nan
    print(f"UNPAIRED {S}, {len(U)} twists: rho_T {t.mean():+.4f}({se(t):.4f})  rho {u.mean():.4f}({se(u):.4f})  fraction {t.mean() / u.mean():+.2f}   values", np.round(np.sort(t), 3))
print("12x12, 10 twists: paired rho_T +0.0146(18), fraction 0.24(3); unpaired -0.0032(8)")
