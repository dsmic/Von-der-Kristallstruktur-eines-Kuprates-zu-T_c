"""How much of the stiffness follows from static current fluctuations? Exact ground state at zero twist (periodic, real), J = dH/dA_x:
  rho = [ <d2H/dA2> - Lambda ] / (4 N),  Lambda = 2 sum_n |<n|J|0>|^2 / (E_n - E_0)
Lanczos started from J|0>: with the n-step tridiagonal matrix T_n of H - E_0, Lambda_n = 2 <J^2> (T_n^-1)_11 grows monotonically to Lambda, so rho_n are upper bounds. rho_1 needs only the
static values <J^2> and <J (H - E_0) J> (single-mode or Bijl-Feynman bound), which a variational state gives without any response calculation.
Usage: python code/ed_current_bound.py Lx Ly Nup Ndn U tp tpp [steps]"""
import sys, os, time
import numpy as np
import scipy.linalg as sl
import scipy.sparse as sp
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ed_flux import basis
Lx, Ly, nu, nd = map(int, sys.argv[1:5]); U, tp, tpp = map(float, sys.argv[5:8]); ns = Lx * Ly; steps = int(sys.argv[8]) if len(sys.argv) > 8 else 40; t0 = time.time()
bonds = [(1, 0, 1.), (0, 1, 1.)] + ([(1, 1, tp), (1, -1, tp)] if tp else []) + ([(2, 0, tpp), (0, 2, tpp)] if tpp else [])
def fwd(states, d):
    idx = {int(s): k for k, s in enumerate(states)}; r, c, v = [], [], []
    for x in range(Lx):
        for y in range(Ly):
            i = x + Lx * y; j = (x + d[0]) % Lx + Lx * ((y + d[1]) % Ly); lo, hi = min(i, j), max(i, j); mb = ((1 << hi) - 1) ^ ((1 << (lo + 1)) - 1)
            for k, s in enumerate(states):
                s = int(s)
                if (s >> i) & 1 and not (s >> j) & 1: r.append(idx[s ^ (1 << i) ^ (1 << j)]); c.append(k); v.append(-1. if bin(s & mb).count("1") % 2 else 1.)
    return sp.csr_matrix((v, (r, c)), shape=(len(states),) * 2)
def ops(st):   # K, J / i (real antisymmetric), d2H/dA2
    K = Jr = D2 = 0
    for dx, dy, t in bonds: M = fwd(st, (dx, dy)); K = K - t * (M + M.T); Jr = Jr - t * dx * (M - M.T); D2 = D2 + t * dx * dx * (M + M.T)
    return [sp.csr_matrix(o) for o in (K, Jr, D2)]
su, sd = basis(ns, nu), basis(ns, nd); A = ops(su); B = A if nu == nd else ops(sd)
cnt = np.array([bin(k).count("1") for k in range(1 << 16)], np.int8); D = cnt[(su[:, None] & sd[None]) & 0xFFFF] + cnt[((su[:, None] & sd[None]) >> 16) & 0xFFFF]
ap = lambda k, V: A[k] @ V + (B[k] @ V.T).T
H = lambda V: ap(0, V) + U * D * V
def lanczos(v, n, coef=None):   # tridiagonal matrix from start vector v; with coef: also the combination of the Lanczos vectors
    v = v / np.linalg.norm(v); vo = 0 * v; be = 0.; al, bs = [], []; out = 0
    for i in range(n):
        if coef is not None: out = out + coef[i] * v
        w = H(v) - be * vo; a = np.vdot(v, w); w -= a * v; al.append(a); be = np.linalg.norm(w); bs.append(be); vo, v = v, w / be
        if coef is None and n > 60 and i % 10 == 9 and i > 40:
            e = sl.eigh_tridiagonal(al, bs[:-1], eigvals_only=True, select="i", select_range=(0, 0))[0]
            if abs(e - getattr(lanczos, "last", 9e9)) < 1e-11: break
            lanczos.last = e
    return np.array(al), np.array(bs), out
g = np.random.default_rng(0).standard_normal((len(su), len(sd))); al, bs, _ = lanczos(g, 400); w, c = sl.eigh_tridiagonal(al, bs[:-1], select="i", select_range=(0, 0)); E0 = w[0]
psi = lanczos(g, len(al), c[:, 0])[2]; psi /= np.linalg.norm(psi); print(f"E0 {E0:.8f}  residual {np.linalg.norm(H(psi) - E0 * psi):.1e}  ({time.time() - t0:.0f} s)", flush=True)
dia = np.vdot(psi, ap(2, psi)); Jp = ap(1, psi); J2 = np.vdot(Jp, Jp); print(f"diamagnetic part / 4N = {dia / (4 * ns):.4f}   <J^2>/N = {J2 / ns:.4f}")
al, bs, _ = lanczos(Jp, steps)
for n in (1, 2, 3, 5, 8, 12, 20, steps):
    T = np.diag(al[:n] - E0) + np.diag(bs[:n - 1], 1) + np.diag(bs[:n - 1], -1); print(f"  step {n:2d}: rho <= {(dia - 2 * J2 * np.linalg.inv(T)[0, 0]) / (4 * ns):.4f}" + ("   mean excitation energy <J(H-E0)J>/<J^2> = %.3f t" % (al[0] - E0) if n == 1 else ""))
w, v = sl.eigh_tridiagonal(al - E0, bs[:-1]); W = J2 * v[0] ** 2; L = 2 * W / w / (4 * ns)     # poles of the current spectrum: weight |<n|J|0>|^2 and contribution to Lambda / 4N
print("excitation energy below (t):   " + " ".join(f"{x:6g}" for x in (.5, 1, 2, 3, 4, 6, 8, 12, 99))); print("  share of <J^2> (%):          " + " ".join(f"{100 * W[w < x].sum() / J2:6.1f}" for x in (.5, 1, 2, 3, 4, 6, 8, 12, 99)))
print("  reduction of rho from there: " + " ".join(f"{L[w < x].sum():6.4f}" for x in (.5, 1, 2, 3, 4, 6, 8, 12, 99)))
print(f"({time.time() - t0:.0f} s)")
