"""Tests of cdmft.py: (1) ED Green's function at U = 0 against (z - h)^-1; (2) small bath (one pole per K, 8+8 orbitals are too few states for errors to hide): full diagonalisation against Lanczos at U = 8;
(3) stiffness at U = 0 with a constant pairing self-energy (s, d) against the second derivative of the BCS energy."""
import warnings; warnings.simplefilter("ignore")
import numpy as np, cdmft as c
rng = np.random.default_rng(0); I = c.Impurity(8); tc = -np.array([[0, 1, 1, 0], [1, 0, 0, 1], [1, 0, 0, 1], [0, 1, 1, 0.]]); tc -= -.3 * np.fliplr(np.eye(4)) * 1.; p = rng.standard_normal(9) * .6; z = 1j * np.array([.1, .5, 2.])
for U, mu in ((0., .3), (8., 1.7)):
    b = c.poles(p, 1); q = I.solve(tc, mu, U, b, 300); G = I.G(z); h = np.zeros((16, 16)); h[:4, :4] = tc - mu * np.eye(4); h[4:8, 4:8] = -tc + mu * np.eye(4)
    for l, (K, e, v1, v2) in enumerate(b): h[8 + l, 8 + l] = e; h[:4, 8 + l] = h[8 + l, :4] = v1 * c.PH[:, K]; h[4:8, 8 + l] = h[8 + l, 4:8] = v2 * c.PH[:, K]
    if U == 0: X = np.stack([np.linalg.inv(zz * np.eye(16) - h)[:8, :8] for zz in z]); print("U = 0: Green's function, largest deviation", np.abs(X - c.toR(G)).max(), " <n>", q["n"], 1 + (lambda e, v: (np.sum(v[:4][:, e < 0] ** 2) - np.sum(v[4:8][:, e < 0] ** 2)) / 4)(*np.linalg.eigh(h)))
    else:
        S = {m: I.S[m] for m in (8, 7, 9)}; D = {}
        for m, s in S.items(): D[m] = np.linalg.eigh(np.stack([s.H(x) for x in np.eye(len(s.st))]))
        e0, v = D[8][0][0], D[8][1][:, 0]; X = np.zeros((3, 8, 8), complex); A = {}
        for o in range(8):
            for dag, m2 in ((1, 9), (0, 7)): t = np.zeros(len(S[m2].st)); u = np.zeros(8); u[o] = 1; c.apply(S[8].st, S[m2].idx, v, u, dag, t); A[o, dag] = D[m2][1].T @ t
        for i in range(8):
            for j in range(8): X[:, i, j] = [(A[i, 1] * A[j, 1] / (zz + e0 - D[9][0])).sum() + (A[i, 0] * A[j, 0] / (zz - e0 + D[7][0])).sum() for zz in z]
        print("U = 8: E0", q["E0"], e0, " Green's function, largest deviation from full diagonalisation", np.abs(X - c.toR(G)).max())
tp, tpp, mu = -.3, .2, -.9
def En(B, A, n):   # ground state energy at fixed Nambu number (no refilling at the nodes); constant terms do not depend on A
    q = c.kgrid(n); X = np.concatenate([q[0], -q[0]]); Y = np.concatenate([q[1], q[1]]); return np.linalg.eigvalsh(c.hN(X, Y, tp, tpp, mu, A) + c.toR(B)[0])[:, :4].sum(1).mean() / 4
for nm, sg in (("s wave", (1, 1, 1, 1)), ("d wave", (0, 0, 1, -1))):
    B = np.zeros((4, 1, 2, 2)); B[:, 0, 0, 1] = B[:, 0, 1, 0] = .3 * np.array(sg); Sf = lambda zz: np.repeat(B, len(zz), 1).astype(complex)
    for nk in (24, 48): print(f"U = 0, {nm}, nk {nk}: D_s {c.stiffness(Sf, tp, tpp, mu, nk):.5f}, from the energy {(En(B, .005, nk) - 2 * En(B, 0., nk) + En(B, -.005, nk)) / .005 ** 2:.5f}")
B = np.zeros((4, 1, 2, 2)); Sf = lambda zz: np.repeat(B, len(zz), 1).astype(complex); print("U = 0, metal, nk 48: D_s", round(c.stiffness(Sf, tp, tpp, mu, 48), 4), "(without a gap the static response vanishes only for dense k)")
