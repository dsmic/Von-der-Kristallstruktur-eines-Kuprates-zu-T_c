"""Evaluation of runs/box/run_proj8.sh by the rule in its header: boundary mean (mixed boundary twice) of the stiffness with one response factor at four projection times, extrapolation rho_inf + a exp(-b t)
with fixed b between 1.5 and 5. Usage: python proj8_ana.py [directory with e<n>_<bx>_<by>_<run>.json]"""
import sys, glob
import numpy as np
import fac_ana as fa
D = sys.argv[1] if len(sys.argv) > 1 else "../data/nqs/box_pb8"; T = {4: .42, 5: .53, 6: .64, 7: .74}; R = []
for n, t in T.items():
    V = []
    for b in ("0_0", "0_-0.5", "-0.5_-0.5"): v, d, _, _ = fa.pool(sorted(glob.glob(f"{D}/e{n}_{b}_[0-9]*.json"))); V.append((v[3], d[3], v[1], d[1]))
    V = np.array(V); w = np.array([1, 2, 1]) / 4; s = lambda k: np.sqrt((w ** 2) @ V[:, k] ** 2); c = np.sum(((V[:, 0] - (w @ V[:, 0])) / V[:, 1]) ** 2); R.append((t, w @ V[:, 0], s(1), w @ V[:, 2], s(3))); print(f"time {t}: one factor {R[-1][1]:.4f}({R[-1][2]:.4f})  without {R[-1][3]:.4f}({R[-1][4]:.4f})  boundaries " + " ".join(f"{x:.4f}({y:.4f})" for x, y in V[:, :2]))
R = np.array(R)
for nm, y, e in (("one factor", R[:, 1], R[:, 2]), ("without factor", R[:, 3], R[:, 4])):
    m = (1 / e ** 2) @ y / (1 / e ** 2).sum(); print(f"{nm}: constant {m:.4f}, chi^2 {np.sum(((y - m) / e) ** 2):.1f} for 3")
    for b in (0, 1.5, 2.5, 3.5, 5): X = np.stack([np.ones(4), R[:, 0] if b == 0 else np.exp(-b * R[:, 0])], 1) / e[:, None]; C = np.linalg.inv(X.T @ X); p = C @ X.T @ (y / e); r = np.sum((X @ p - y / e) ** 2); print((f"  straight line: slope {p[1]:.3f}({np.sqrt(C[1, 1]):.3f})" if b == 0 else f"  b {b}: rho_inf {p[0]:.4f}({np.sqrt(C[0, 0]):.4f})") + f"  chi^2 {r:.1f} for 2")
