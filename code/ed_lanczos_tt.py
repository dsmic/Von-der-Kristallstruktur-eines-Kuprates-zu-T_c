"""Ground-state energy, plain Lanczos (3 vectors), Hubbard with t, t', t'' and boundary twists phx, phy.
Hamiltonian exactly as in nqs_sbp.py: sum over sites r and bond vectors b of -t_b e^{i A.b} c+_{r+b} c_r + h.c.,
bonds (1,0),(0,1) t=1; (1,1),(1,-1) t'; (2,0),(0,2) t''; uniform gauge A = (phx/Lx, phy/Ly).
On short clusters (L=4: (2,0) and (-2,0) reach the same site) bonds are summed like in nqs_sbp.py, i.e. the
free dispersion is eps(k) = -2(cx+cy) - 4t' cx cy - 2t''(cos2kx+cos2ky) on the cluster k grid.
Usage: python code/ed_lanczos_tt.py Lx Ly Nup Ndn U tp tpp [phx phy [V1,V2,V3,V4]]  -> JSON line appended to data/ed/ed_lanczos_tt.jsonl
(optional extended Hubbard sum_<ij> V n_i n_j on shells (1,0)/(1,1)/(2,0)/(2,1), convention as nqs_sbp.py --V; 14.12.2026)
"""
import json
import os
import sys
import time

import numpy as np
import scipy.linalg as sl
import scipy.sparse as sp

sys.path.insert(0, os.path.dirname(__file__))
from ed_flux import basis  # noqa: E402

Lx, Ly, nu, nd = map(int, sys.argv[1:5]); U, tp, tpp = map(float, sys.argv[5:8])
phx, phy = (float(sys.argv[8]), float(sys.argv[9])) if len(sys.argv) > 9 else (0.0, 0.0)
VN = [float(v) for v in sys.argv[10].split(",")] if len(sys.argv) > 10 else []
ns = Lx * Ly; t0 = time.time(); AX, AY = phx / Lx, phy / Ly
bonds = [(1, 0, 1.0), (0, 1, 1.0)] + ([(1, 1, tp), (1, -1, tp)] if tp else []) + ([(2, 0, tpp), (0, 2, tpp)] if tpp else [])
cplx = (phx % (2 * np.pi) != 0) or (phy % (2 * np.pi) != 0)


def fwd(states, d):
    """sum_r c+_{r+d} c_r on one spin species, coefficient 1, fermion signs for site order i = x + Lx y"""
    idx = {int(s): k for k, s in enumerate(states)}
    rows, cols, vals = [], [], []
    for x in range(Lx):
        for y in range(Ly):
            i = x + Lx * y; j = (x + d[0]) % Lx + Lx * ((y + d[1]) % Ly)
            if i == j:
                continue
            lo, hi = min(i, j), max(i, j)
            mb = ((1 << hi) - 1) ^ ((1 << (lo + 1)) - 1)
            for k, s in enumerate(states):
                s = int(s)
                if (s >> i) & 1 and not (s >> j) & 1:
                    rows.append(idx[s ^ (1 << i) ^ (1 << j)]); cols.append(k)
                    vals.append(-1.0 if bin(s & mb).count("1") % 2 else 1.0)
    return sp.csr_matrix((vals, (rows, cols)), shape=(len(states),) * 2)


def kin(states):
    K = 0
    for dx, dy, t in bonds:
        M = fwd(states, (dx, dy)); ph = np.exp(1j * (AX * dx + AY * dy))
        K = K - t * (ph * M + np.conj(ph) * M.T)
    K = sp.csr_matrix(K)
    return K if cplx else K.real.tocsr()


su, sd = basis(ns, nu), basis(ns, nd)
Ku = kin(su); Kd = Ku if nd == nu else kin(sd)
cnt = np.array([bin(int(x)).count("1") for x in range(1 << 16)], np.int8)
D = np.empty((len(su), len(sd)), np.int8)
for k, a_ in enumerate(su):
    D[k] = cnt[(a_ & sd) & 0xFFFF] + cnt[((a_ & sd) >> 16) & 0xFFFF]
if any(VN):   # diagonal U*docc + sum_<ij> V n_i n_j, then U = 1
    VSH = [[(1, 0), (0, 1)], [(1, 1), (1, -1)], [(2, 0), (0, 2)], [(2, 1), (1, 2), (2, -1), (1, -2)]]
    bu = lambda i: ((su >> i) & 1).astype(np.float64)[:, None]; bd = lambda i: ((sd >> i) & 1).astype(np.float64)[None, :]
    Dv = U * D.astype(np.float64)
    for vn, sh in zip(VN, VSH):
        if vn:
            for x in range(Lx):
                for y in range(Ly):
                    for dx, dy in sh:
                        i, j = x + Lx * y, (x + dx) % Lx + Lx * ((y + dy) % Ly)
                        Dv += vn * (bu(i) + bd(i)) * (bu(j) + bd(j))
    D = Dv; U = 1.0
dt = np.complex128 if cplx else np.float64
print(f"dim {len(su)}x{len(sd)} = {len(su) * len(sd):.3e}, setup {time.time() - t0:.0f}s", file=sys.stderr, flush=True)


def H(V):
    W = Ku @ V
    W += (Kd @ V.T).T
    W += U * D * V
    return W


rng = np.random.default_rng(0)
if os.environ.get("START") == "K0":   # Slater determinant of the closed shell without twist: total momentum 0 is conserved, so the lowest state of that sector is found (what a translation-invariant NQS can reach),
    k_ = np.array([(2 * np.pi * a_ / Lx, 2 * np.pi * b_ / Ly) for b_ in range(Ly) for a_ in range(Lx)]); e_ = -2 * np.cos(k_).sum(1) - 4 * tp * np.cos(k_).prod(1) - 2 * tpp * np.cos(2 * k_).sum(1)   # not the ground state
    def det_(st, n_):   # after a level crossing. Rounding mixes in lower states of other sectors after 100-200 steps: read the plateau of E0
        o_ = np.argsort(e_, kind="stable"); assert e_[o_[n_]] - e_[o_[n_ - 1]] > 1e-9; r_ = np.array([(i % Lx, i // Lx) for i in range(ns)]); P_ = np.exp(1j * r_ @ k_[o_[:n_]].T)
        return np.linalg.det(np.stack([P_[[i for i in range(ns) if int(q) >> i & 1]] for q in st]))
    v = np.outer(det_(su, nu), det_(sd, nd)); v = (v * np.exp(-1j * np.angle(v.flat[np.argmax(abs(v))]))).astype(dt) if cplx else (v * np.exp(-1j * np.angle(v.flat[np.argmax(abs(v))]))).real; v /= np.linalg.norm(v)
else:
    v = rng.standard_normal((len(su), len(sd))).astype(dt); v /= np.linalg.norm(v)
vold = np.zeros_like(v); beta = 0.0; al, be = [], []; Eold = 0.0
for it in range(1, 600):
    w = H(v)
    alpha = np.vdot(v, w).real
    w -= alpha * v + beta * vold
    al.append(alpha)
    beta = np.linalg.norm(w); be.append(beta)
    vold, v = v, w / beta
    del w
    if it % 10 == 0:
        E = sl.eigh_tridiagonal(np.array(al), np.array(be[:-1]), eigvals_only=True, select="i", select_range=(0, 1))
        print(f"it {it}: E0={E[0]:.12f} E1={E[1]:.12f} ({time.time() - t0:.0f}s)", file=sys.stderr, flush=True)
        if abs(E[0] - Eold) < 1e-11:
            break
        Eold = E[0]
res = dict(Lx=Lx, Ly=Ly, Nup=nu, Ndn=nd, U=float(sys.argv[5]), V=VN, tp=tp, tpp=tpp, phx=phx, phy=phy, E0=float(E[0]), E1=float(E[1]), iters=it,
           time=time.time() - t0)
print(json.dumps(res))
os.makedirs("data/ed", exist_ok=True)
with open("data/ed/ed_lanczos_tt.jsonl", "a") as f:
    f.write(json.dumps(res) + "\n")
