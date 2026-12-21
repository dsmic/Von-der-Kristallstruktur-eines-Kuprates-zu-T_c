"""Ground-state energy, plain Lanczos (3 vectors), numba-parallel matrix-free H*v, Hubbard with t, t', t''.
Same Hamiltonian as nqs_sbp.py / ed_lanczos_tt.py, but twists only 0 or pi, implemented as real boundary signs
(gauge-equivalent to the uniform gauge of nqs_sbp.py: a bond crossing the x boundary w times gets (-1)^w for phx = pi).
Real float64 vectors -> memory ~ 3*8 + 1 bytes per state (6x3 8+8: 1.9e9 states, ~47 GB).
Usage: python code/ed_lanczos_nb.py Lx Ly Nup Ndn U tp tpp phx_pi phy_pi [V1,V2,V3,V4]  (phx_pi, phy_pi in {0, 1})
       optional extended Hubbard sum_<ij> V n_i n_j on shells (1,0)/(1,1)/(2,0)/(2,1), bond convention as nqs_sbp.py --V
       -> JSON line appended to data/ed/ed_lanczos_tt.jsonl (same file as ed_lanczos_tt.py, key "code": "nb")
"""
import itertools
import json
import os
import sys
import time

import numba as nb
import numpy as np
import scipy.linalg as sl

Lx, Ly, nu, nd = map(int, sys.argv[1:5]); U, tp, tpp = map(float, sys.argv[5:8]); bx, by = int(sys.argv[8]), int(sys.argv[9])
VN = [float(v) for v in sys.argv[10].split(",")] if len(sys.argv) > 10 else []
ns = Lx * Ly; t0 = time.time()
bonds = [(1, 0, 1.0), (0, 1, 1.0)] + ([(1, 1, tp), (1, -1, tp)] if tp else []) + ([(2, 0, tpp), (0, 2, tpp)] if tpp else [])


def basis(n):
    return np.array(sorted(sum(1 << i for i in c) for c in itertools.combinations(range(ns), n)), dtype=np.int64)


def kin_csr(states):
    """one-spin kinetic matrix sum_b -t_b (c+_{r+b} c_r + h.c.) with boundary signs, as CSR (ptr, idx, val)"""
    idx = {int(s): k for k, s in enumerate(states)}
    ent = {}
    for dx, dy, t in bonds:
        for x in range(Lx):
            for y in range(Ly):
                xj, yj = x + dx, y + dy; wx, wy = xj // Lx, yj // Ly
                i = x + Lx * y; j = xj % Lx + Lx * (yj % Ly)
                if i == j:
                    continue
                bsign = (-1.0) ** (bx * abs(wx) + by * abs(wy))
                lo, hi = min(i, j), max(i, j); mb = ((1 << hi) - 1) ^ ((1 << (lo + 1)) - 1)
                for k, s in enumerate(states):
                    s = int(s)
                    if (s >> i) & 1 and not (s >> j) & 1:
                        k2 = idx[s ^ (1 << i) ^ (1 << j)]
                        v = -t * bsign * (-1.0 if bin(s & mb).count("1") % 2 else 1.0)
                        ent[(k2, k)] = ent.get((k2, k), 0.0) + v      # c+_j c_i
                        ent[(k, k2)] = ent.get((k, k2), 0.0) + v      # h.c. (real)
    rows = [[] for _ in range(len(states))]
    for (r, c), v in ent.items():
        if v != 0.0:
            rows[r].append((c, v))
    ptr = np.zeros(len(states) + 1, np.int64); ci, cv = [], []
    for r in range(len(states)):
        rows[r].sort(); ptr[r + 1] = ptr[r] + len(rows[r]); ci += [c for c, _ in rows[r]]; cv += [v for _, v in rows[r]]
    return ptr, np.array(ci, np.int64), np.array(cv, np.float64)


@nb.njit(parallel=True, cache=True)
def hv(V, W, up_ptr, up_idx, up_val, dn_ptr, dn_idx, dn_val, D, U):
    na, nb_ = V.shape
    for a in nb.prange(na):
        for b in range(nb_):
            W[a, b] = U * D[a, b] * V[a, b]
        for p in range(up_ptr[a], up_ptr[a + 1]):
            a2 = up_idx[p]; c = up_val[p]
            for b in range(nb_):
                W[a, b] += c * V[a2, b]
        for b in range(nb_):
            s = 0.0
            for p in range(dn_ptr[b], dn_ptr[b + 1]):
                s += dn_val[p] * V[a, dn_idx[p]]
            W[a, b] += s


@nb.njit(parallel=True, cache=True)
def dot(x, y):
    s = 0.0
    for a in nb.prange(x.shape[0]):
        r = 0.0
        for b in range(x.shape[1]):
            r += x[a, b] * y[a, b]
        s += r
    return s


@nb.njit(parallel=True, cache=True)
def axpy2(w, alpha, v, beta, vold):          # w -= alpha v + beta vold
    for a in nb.prange(w.shape[0]):
        for b in range(w.shape[1]):
            w[a, b] -= alpha * v[a, b] + beta * vold[a, b]


@nb.njit(parallel=True, cache=True)
def scale(x, c):
    for a in nb.prange(x.shape[0]):
        for b in range(x.shape[1]):
            x[a, b] *= c


@nb.njit(parallel=True, cache=True)
def docc(su, sd, D):
    for a in nb.prange(su.shape[0]):
        for b in range(sd.shape[0]):
            x = su[a] & sd[b]; c = 0
            while x:
                x &= x - 1; c += 1
            D[a, b] = c


@nb.njit(parallel=True, cache=True)
def vdiag(su, sd, D, bi, bj, bv):
    for a in nb.prange(su.shape[0]):
        for b in range(sd.shape[0]):
            e = 0.0
            for k in range(bi.shape[0]):
                ni = ((su[a] >> bi[k]) & 1) + ((sd[b] >> bi[k]) & 1); nj = ((su[a] >> bj[k]) & 1) + ((sd[b] >> bj[k]) & 1)
                e += bv[k] * ni * nj
            D[a, b] += e


@nb.njit(parallel=True, cache=True)
def randfill(V, seed):
    for a in nb.prange(V.shape[0]):
        np.random.seed(seed + a)
        for b in range(V.shape[1]):
            V[a, b] = np.random.standard_normal()


su, sd = basis(nu), basis(nd)
Ku = kin_csr(su); Kd = Ku if nd == nu else kin_csr(sd)
D = np.empty((len(su), len(sd)), np.int8); docc(su, sd, D)
if any(VN):   # diagonal U*docc + sum V n_i n_j as float64 matrix, hv then with U = 1
    VSH = [[(1, 0), (0, 1)], [(1, 1), (1, -1)], [(2, 0), (0, 2)], [(2, 1), (1, 2), (2, -1), (1, -2)]]
    bl = [(x + Lx * y, (x + dx) % Lx + Lx * ((y + dy) % Ly), vn) for vn, sh in zip(VN, VSH) if vn for x in range(Lx) for y in range(Ly) for dx, dy in sh]
    D = U * D.astype(np.float64); vdiag(su, sd, D, np.array([b[0] for b in bl]), np.array([b[1] for b in bl]), np.array([b[2] for b in bl])); U = 1.0
print(f"dim {len(su)}x{len(sd)} = {len(su) * len(sd):.3e}, setup {time.time() - t0:.0f}s, threads {nb.get_num_threads()}",
      file=sys.stderr, flush=True)
v = np.empty((len(su), len(sd))); randfill(v, 12345); scale(v, 1.0 / np.sqrt(dot(v, v)))
vold = np.zeros_like(v); w = np.empty_like(v); beta = 0.0; al, be = [], []; Eold = 0.0
for it in range(1, 600):
    hv(v, w, *Ku, *Kd, D, U)
    alpha = dot(v, w); axpy2(w, alpha, v, beta, vold); al.append(alpha)
    beta = np.sqrt(dot(w, w)); be.append(beta)
    scale(w, 1.0 / beta)
    vold, v, w = v, w, vold                   # rotate buffers: new v = normalised w, old v -> vold, old vold reused as w
    if it % 10 == 0:
        E = sl.eigh_tridiagonal(np.array(al), np.array(be[:-1]), eigvals_only=True, select="i", select_range=(0, 1))
        print(f"it {it}: E0={E[0]:.12f} E1={E[1]:.12f} ({time.time() - t0:.0f}s)", file=sys.stderr, flush=True)
        if abs(E[0] - Eold) < 1e-11:
            break
        Eold = E[0]
res = dict(Lx=Lx, Ly=Ly, Nup=nu, Ndn=nd, U=float(sys.argv[5]), V=VN, tp=tp, tpp=tpp, phx=np.pi * bx, phy=np.pi * by, E0=float(E[0]), E1=float(E[1]),
           iters=it, time=time.time() - t0, code="nb")
print(json.dumps(res))
os.makedirs("data/ed", exist_ok=True)
with open("data/ed/ed_lanczos_tt.jsonl", "a") as f:
    f.write(json.dumps(res) + "\n")
