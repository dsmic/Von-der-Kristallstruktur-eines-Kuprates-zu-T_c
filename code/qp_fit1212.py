"""BCS fit of the 12x12 APBC/APBC 64+64 quasiparticle energies (q1212_*, 5090, data/nqs/q1212/v5090).
eps = mu +- sqrt((Z(ef-mu0))^2 + (D g/2)^2), g = cos kx - cos ky, ef with t'=-0.19, t''=0.18; k = qK - 1/2 (2pi/12).
Chi2 profile in D with 0.02 systematic error (scatter of the exactly degenerate pair addAN/addANp). Run from the repo root."""
import json, numpy as np
from scipy.optimize import least_squares
P = "data/nqs/q1212/v5090/"
g0 = json.load(open(P + "g1212_A0b.json")); E0, dE0 = g0["E"], g0["dE"]
S = [("addN", (3, 3), 1), ("addAN", (2, 5), 1), ("addANp", (5, 2), 1), ("addAN2", (2, 6), 1), ("remT", (2, 4), -1)]
def disp(k):
    cx, cy = np.cos(k[0]), np.cos(k[1])
    return -2 * (cx + cy) - 4 * (-0.19) * cx * cy - 2 * 0.18 * (np.cos(2 * k[0]) + np.cos(2 * k[1])), cx - cy
rows = []
print(f"GS g1212_A0b E {E0:.4f}({dE0*1e4:.0f})")
for t, qK, s in S:
    d = json.load(open(P + f"q1212_{t}.json")); E, dE = d["E"], d["dE"]
    k = 2 * np.pi * (np.array(qK) - 0.5) / 12; ef, g = disp(k)
    eps = (E0 - E) if s < 0 else (E - E0); err = np.hypot(dE, dE0)
    rows.append((t, ef, g, s, eps, err)); print(f"{t:7s} k {np.array(qK)-0.5} ef {ef:+.3f} g {g:+.3f}  E {E:.4f}({dE*1e4:.0f})  eps {eps:.4f}({err*1e4:.0f})  varE {d['varE']:.2f}")
ef, g, s, y, e = (np.array([r[i] for r in rows]) for i in (1, 2, 3, 4, 5))
es = np.hypot(e, 0.02)
def model(p, gap=True):
    mu, Z, mu0, D = p if gap else (*p, 0.0)
    return mu + s * np.sqrt((Z * (ef - mu0)) ** 2 + (D * g / 2) ** 2)
for gap, p0 in ((True, [2.0, 0.6, -0.5, 0.5]), (False, [2.0, 0.6, -0.5])):
    best = None
    for mu0 in np.linspace(-0.9, -0.2, 15):   # several starts (mu0 enters through |ef - mu0|)
        p0[2] = mu0; r = least_squares(lambda p: (model(p, gap) - y) / es, p0)
        if best is None or r.cost < best.cost: best = r
    r = best; cov = np.linalg.pinv(r.jac.T @ r.jac)
    print("gap  " if gap else "nogap", "mu,Z,mu0" + (",D" if gap else ""), np.round(r.x, 4), "+-", np.round(np.sqrt(np.diag(cov)), 4),
          f"chi2 {2*r.cost:.1f}/{len(y)-len(p0)}")
    print("   resid(sigma):", " ".join(f"{t}:{v:+.1f}" for t, v in zip([q[0] for q in rows], r.fun)))
print("--- profile in D")
for D in (0, 0.1, 0.2, 0.3, 0.4, 0.6, 0.8, 1.0, 1.2):
    best = min((least_squares(lambda p: (model([*p, D]) - y) / es, [2.0, 0.6, m0]) for m0 in np.linspace(-0.9, -0.2, 15)), key=lambda r: r.cost)
    print(f"D {D:.2f} chi2 {2*best.cost:7.1f}  mu,Z,mu0 {np.round(best.x,3)}")
d = {r[0]: r for r in rows}
for a, b in (("addAN", "addN"), ("addANp", "addAN"), ("addAN2", "addAN"), ("addN", "remT")):
    print(f"{a}-{b}: {d[a][4]-d[b][4]:+.4f} +- {np.hypot(d[a][5], d[b][5]):.4f}")
