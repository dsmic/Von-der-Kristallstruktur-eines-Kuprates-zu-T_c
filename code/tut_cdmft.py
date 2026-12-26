"""Example of notes/tutorial_cluster_dmft.md: dynamical mean-field theory in 60 lines. Single-site DMFT for the half-filled Hubbard model on the Bethe lattice (half bandwidth D = 1, semicircular density of
states) at T = 0; impurity with 5 bath orbitals, full diagonalisation (at most 400 states). Self-consistency: hybridisation = D^2 / 4 G(i w). Output: quasiparticle weight Z and double occupancy for growing U,
each U started from the bath of the previous one. Runs in about 20 seconds. Usage: python code/tut_cdmft.py [-v]   (-v: every iteration of the first U)"""
import sys, itertools
import numpy as np
from scipy.optimize import least_squares
D, NS, BETA = 1., 6, 200.; W = (2 * np.arange(200) + 1) * np.pi / BETA; IW = 1j * W; FIT = W < 3 * D   # impurity + 5 bath orbitals; the spacing of the frequencies plays the role of a small temperature

def bath(p): e1, e2, v0, v1, v2 = p; return np.array([0, e1, -e1, e2, -e2]), np.array([v0, v1, v1, v2, v2])   # particle-hole symmetric poles
def hyb(p, z): e, v = bath(p); return (v ** 2 / (z[:, None] - e)).sum(1)

def sector(n):   # all ways to put n electrons of one spin on the orbitals, as bit patterns
    return [sum(1 << i for i in c) for c in itertools.combinations(range(NS), n)]
def hops(st, h):   # one-particle Hamiltonian h in the basis st (one spin), with fermion signs
    pos = {s: k for k, s in enumerate(st)}; H = np.zeros((len(st), len(st)))
    for k, s in enumerate(st):
        for j in range(NS):
            if s >> j & 1:
                t = s ^ (1 << j)
                for i in range(NS):
                    if h[i, j] and not t >> i & 1: H[pos[t | 1 << i], k] += h[i, j] * (-1) ** (bin(s & ((1 << j) - 1)).count("1") + bin(t & ((1 << i) - 1)).count("1"))
    return H
def spectrum(p, U, nu, nd):   # eigenstates with nu up and nd down electrons; the up index is the first one
    e, v = bath(p); h = np.diag(np.append(-U / 2, e)); h[0, 1:] = h[1:, 0] = v; A, B = sector(nu), sector(nd); occ = lambda S: np.array([s & 1 for s in S])
    H = np.kron(hops(A, h), np.eye(len(B))) + np.kron(np.eye(len(A)), hops(B, h)) + U * np.diag(np.kron(occ(A), occ(B))); return A, B, *np.linalg.eigh(H)
def solve(p, U):   # impurity Green's function from all transitions with one electron more (Lehmann representation) and the double occupancy
    n = NS // 2; A, B, E, X = spectrum(p, U, n, n); g = X[:, 0].reshape(len(A), len(B)); C, _, F, Y = spectrum(p, U, n + 1, n); add = np.zeros((len(C), len(B)))
    for k, s in enumerate(A):
        if not s & 1: add[C.index(s | 1)] = g[k]   # c^+ on orbital 0: no sign
    w = (Y.T @ add.ravel()) ** 2; G = lambda z: (w / (z[:, None] + E[0] - F)).sum(1); up, dn = (np.array([s & 1 for s in S]) for S in (A, B))
    return lambda z: G(z) - G(-z), (g ** 2 * np.outer(up, dn)).sum()   # half filling: the removal part mirrors the addition part
def dmft(U, p, log=False):
    for it in range(300):
        G, docc = solve(p, U); target = D ** 2 / 4 * G(IW); f = lambda q: (hyb(q, IW) - target).imag[FIT] / np.sqrt(W[FIT])
        q = least_squares(f, p).x; change = np.abs(hyb(q, IW) - hyb(p, IW))[FIT].max()
        if log: S = IW - hyb(p, IW) - 1 / G(IW); print(f"    iteration {it:2d}: change of the bath {change:.1e}, Z {1 / (1 - S[0].imag / W[0]):.4f}")
        if change < 1e-5: break
        p = .5 * p + .5 * q
    S = IW - hyb(p, IW) - 1 / G(IW); return p, 1 / (1 - S[0].imag / W[0]), docc, np.abs(f(q)).max(), it

if __name__ == "__main__":
    # test at U = 0: the exact lattice Green's function of the semicircle is known
    p, Z, d, fit, it = dmft(0., np.array([.3, .8, .2, .3, .2])); ex = 2 * (IW - 1j * np.sqrt(W ** 2 + 1)); print(f"U = 0: Z {Z:.6f} (exact 1), double occupancy {d:.4f} (exact 0.25), G(iw) off by at most {np.abs(solve(p, 0.)[0](IW) - ex)[FIT].max():.3f} (5 poles instead of a continuum)")
    print("  U/D       Z     <nn>  iterations"); p = np.array([.3, .8, .2, .3, .2])
    for U in (.5, 1., 1.5, 2., 2.25, 2.5, 2.75, 3., 3.5): p, Z, d, _, it = dmft(U, p, "-v" in sys.argv and U == .5); print(f" {U:5.2f}  {Z:7.4f}  {d:.4f}  {it + 1:4d}")
