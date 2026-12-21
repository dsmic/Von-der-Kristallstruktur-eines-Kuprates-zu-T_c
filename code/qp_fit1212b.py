"""QP analysis of 12x12 APBC/APBC 64+64, both 5090 series (q1212 + q1212b), reference GS g1212_A0c (same 200-it protocol).
Per k with add+rem pair: 2E = eps_add - eps_rem (independent of mu) and midpoint m = (E+ - E-)/2 (independent of E0).
BCS: m = mu for all k. Fits: (a) BCS eps = mu +- sqrt((Z(ef-mu0))^2+(D g/2)^2) on all points,
(b) the same with a k-dependent midpoint mu + c*ef (simplest asymmetry). Systematic error 0.02 as in qp_fit1212.py. Run from the repo root."""
import json, numpy as np
from scipy.optimize import least_squares
P1, P2 = "data/nqs/q1212/v5090/", "data/nqs/q1212b/v5090b/"
g0 = json.load(open(P2 + "g1212_A0c.json")); E0, dE0 = g0["E"], g0["dE"]
S = [("addN", (3, 3), 1, P1), ("addAN", (2, 5), 1, P1), ("addANp", (5, 2), 1, P1), ("addAN2", (2, 6), 1, P1), ("remT", (2, 4), -1, P1),
     ("remN", (3, 3), -1, P2), ("remAN", (2, 5), -1, P2), ("addT", (2, 4), 1, P2)]
def disp(k):
    cx, cy = np.cos(k[0]), np.cos(k[1])
    return -2 * (cx + cy) - 4 * (-0.19) * cx * cy - 2 * 0.18 * (np.cos(2 * k[0]) + np.cos(2 * k[1])), cx - cy
rows, raw = [], {}
print(f"GS g1212_A0c E {E0:.4f}({dE0*1e4:.0f})")
for t, qK, s, P in S:
    d = json.load(open(P + f"q1212_{t}.json")); E, dE = d["E"], d["dE"]; raw[t] = (E, dE)
    k = 2 * np.pi * (np.array(qK) - 0.5) / 12; ef, g = disp(k)
    eps = (E0 - E) if s < 0 else (E - E0); err = np.hypot(dE, dE0)
    rows.append((t, ef, g, s, eps, err))
    print(f"{t:7s} k/pi {np.round(k/np.pi,3)} ef {ef:+.3f} g {g:+.3f}  eps {eps:.4f}({err*1e4:.0f})  varE {d['varE']:.2f}")
print("--- pairs (2E, midpoint)")
for lab, a, b in (("N", "addN", "remN"), ("AN", "addAN", "remAN"), ("T", "addT", "remT")):
    (Ea, da), (Eb, db) = raw[a], raw[b]
    gap = Ea + Eb - 2 * E0; egap = np.sqrt(da**2 + db**2 + (2 * dE0)**2)
    m = (Ea - Eb) / 2; em = np.hypot(da, db) / 2
    r = [q for q in rows if q[0] == a][0]
    print(f"{lab:3s} ef {r[1]:+.3f} |g| {abs(r[2]):.3f}  2E {gap:+.4f}({egap*1e4:.0f})  E {gap/2:.4f}  mid {m:.4f}({em*1e4:.0f})")
ef, g, s, y, e = (np.array([r[i] for r in rows]) for i in (1, 2, 3, 4, 5))
es = np.hypot(e, 0.02); names = [q[0] for q in rows]
def model(p, kind):
    if kind == "bcs":   mu, Z, mu0, D = p; c = 0.0
    if kind == "nogap": mu, Z, mu0 = p; D = c = 0.0
    if kind == "asym":  mu, Z, mu0, D, c = p
    return mu + c * ef + s * np.sqrt((Z * (ef - mu0)) ** 2 + (D * g / 2) ** 2)
for kind, p0 in (("bcs", [1.9, 0.6, -0.5, 0.5]), ("nogap", [1.9, 0.6, -0.5]), ("asym", [1.9, 0.6, -0.5, 0.5, 0.0])):
    best = None
    for mu0 in np.linspace(-0.9, 0.3, 25):
        p0[2] = mu0; r = least_squares(lambda p: (model(p, kind) - y) / es, p0)
        if best is None or r.cost < best.cost: best = r
    r = best; cov = np.linalg.pinv(r.jac.T @ r.jac)
    lab = {"bcs": "mu,Z,mu0,D", "nogap": "mu,Z,mu0", "asym": "mu,Z,mu0,D,c"}[kind]
    print(f"{kind:5s} {lab}", np.round(r.x, 4), "+-", np.round(np.sqrt(np.diag(cov)), 4), f"chi2 {2*r.cost:.1f}/{len(y)-len(p0)}")
    print("   resid(sigma):", " ".join(f"{t}:{v:+.1f}" for t, v in zip(names, r.fun)))
