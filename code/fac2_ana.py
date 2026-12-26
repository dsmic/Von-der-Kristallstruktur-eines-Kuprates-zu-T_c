"""Evaluation of --rho_fac2 runs: stiffness with one and with two response factors (field early / late in the projection), jackknife over the chain blocks and cross validation (factors from one half
of the blocks, energy from the other). Boundaries of the same state can be averaged: python fac2_ana.py [-w] run1.json run2.json ...  (-w: mixed boundary "_0_-0.5_" counts twice)"""
import sys, json
import numpy as np
MU = 1.7
def kbh(S, nf):   # sums w, X, D, N, b1, b2, 3 x (Y1, Y2, YN), E
    q = S[1:] / S[0]; X, K, N, b1, b2 = q[:5]; E = q[14]; h = [q[5 + 3 * i] - MU * q[7 + 3 * i] - (E - MU * N) * q[6 + 3 * i] for i in range(3)]
    return np.array([K, b1, b2, *h]) / nf
def rho(c, two):
    b = c[1:3]; H = np.array([[c[3], c[4]], [c[4], c[5]]]); S = np.eye(2) if two else np.ones((1, 2)); g = -np.linalg.solve(S @ H @ S.T, S @ b); return c[0] + (S @ b) @ g, S.T @ g
def load(files, weighted):
    global MU; G = {}
    for f in files:
        r = json.load(open(f)); MU = r.get("mu_e", 1.7); key = (r["tsx"], r["tsy"]); B = sum(np.array(r[k]) for k in ("fac2_x", "fac2_y") if k in r); G.setdefault(key, []).append(B); nf = 4 * r["Lx"] * r["Ly"]
    w = {k: (2. if weighted and k[0] != k[1] else 1.) for k in G}; W = sum(w.values()); return {k: np.concatenate(v) for k, v in G.items()}, {k: v / W for k, v in w.items()}, nf
def main(files, weighted):
    G, w, nf = load(files, weighted); av = lambda M: sum(w[k] * kbh((M[k][:, None] * G[k]).sum(0), nf) for k in G); one = {k: np.ones(len(B)) for k, B in G.items()}
    def jk(F):
        v = np.asarray(F(one)); s2 = 0
        for k, B in G.items(): j = np.array([F({**one, k: one[k] - np.eye(len(B))[i]}) for i in range(len(B))]); s2 = s2 + (len(B) - 1) * j.var(0)
        return v, np.sqrt(s2)
    def cv(M, two):
        o = []
        for r in (0, 1, 2, 3):
            A = {k: M[k] * np.isin(np.arange(len(M[k])) % 4, (r, (r + 1) % 4)) for k in M}; g = rho(av(A), two)[1]; c = av({k: M[k] - A[k] for k in M}); o.append(c[0] + 2 * c[1:3] @ g + g @ np.array([[c[3], c[4]], [c[4], c[5]]]) @ g)
        return np.mean(o)
    p = lambda t, F: print(f"  {t:34s} " + " ".join("%.4f(%.4f)" % t_ for t_ in zip(*map(np.atleast_1d, jk(F)))))
    print(f"{sum(map(len, G.values()))} chain blocks, {len(G)} boundaries"); p("rho_a", lambda M: av(M)[:3].sum()); p("one factor", lambda M: rho(av(M), 0)[0]); p("two factors", lambda M: rho(av(M), 1)[0]); p("two factors - one factor", lambda M: rho(av(M), 1)[0] - rho(av(M), 0)[0]); p("two factors, cross validated", lambda M: cv(M, 1)); p("factors early, late", lambda M: rho(av(M), 1)[1])
    ev = lambda M: (lambda c: np.linalg.eigvalsh(np.array([[c[3], c[4]], [c[4], c[5]]])))(av(M)); l, d = jk(ev); p("eigenvalues of H / 4N", ev)
    if l[0] < 3 * d[0]: print("  WARNING: the smaller eigenvalue of H is not significantly positive: one combination of the two factors has no measurable effect, the two-factor value is not a minimum (theorem 7 does not apply); use one factor")
if __name__ == "__main__": a = sys.argv[1:]; main([x for x in a if x != "-w"], "-w" in a)
