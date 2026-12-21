"""Like code/ed_lanczos.py, but restricted to the total-momentum sector T_x = exp(i 2 pi m / Lx) (translation along x, the
twist direction). The twisted H (uniform phase A on every x bond) commutes with T_x; the Lanczos vectors are projected onto
the sector after every H application. Branch picture (Byers-Yang): theta = Lx*A; theta -> theta + 2 pi maps sector m to
m + N (mod Lx); a paired state's second minimum near theta = pi sits in sector m = N/2 (mod Lx) relative to the theta=0 one.
Usage: python code/ed_lanczos_k.py Lx Ly Nup Ndn U A m   -> JSON line, appended to data/ed/ed_flux_k.jsonl
"""
import json
import os
import sys
import time

import numpy as np
import scipy.linalg as sl

sys.path.insert(0, os.path.dirname(__file__))
from ed_flux import basis, hop_matrices  # noqa: E402

Lx, Ly, nu, nd = map(int, sys.argv[1:5]); U = float(sys.argv[5]); A = float(sys.argv[6]); m = int(sys.argv[7])
ns = Lx * Ly; t0 = time.time()
su, sd = basis(ns, nu), basis(ns, nd)
Xu, Yu = hop_matrices(Lx, Ly, su)
Xd, Yd = (Xu, Yu) if nd == nu else hop_matrices(Lx, Ly, sd)
Ku = (-(np.exp(1j * A) * Xu + np.exp(-1j * A) * Xu.T) - (Yu + Yu.T)).tocsr()
Kd = (-(np.exp(1j * A) * Xd + np.exp(-1j * A) * Xd.T) - (Yd + Yd.T)).tocsr()
cnt = np.array([bin(int(x)).count("1") for x in range(1 << 16)], np.int8)
D = np.empty((len(su), len(sd)), np.int8)
for k, a_ in enumerate(su):
    D[k] = cnt[(a_ & sd) & 0xFFFF] + cnt[((a_ & sd) >> 16) & 0xFFFF]


def transl(states):
    """signed permutation of T_x (site i = x + Lx*y -> (x+1)%Lx + Lx*y): T|s> = sign * |perm>"""
    idx = {int(s): k for k, s in enumerate(states)}
    perm = np.empty(len(states), np.int64); sgn = np.empty(len(states))
    for k, s in enumerate(states):
        occ = [i for i in range(ns) if (int(s) >> i) & 1]          # c+_{i1} c+_{i2} ... with i1 < i2 < ...
        new = [(i % Lx + 1) % Lx + Lx * (i // Lx) for i in occ]
        inv = sum(1 for p in range(len(new)) for q in range(p + 1, len(new)) if new[p] > new[q])
        perm[k] = idx[sum(1 << i for i in new)]; sgn[k] = -1.0 if inv % 2 else 1.0
    return perm, sgn


pu, gu = transl(su); pd, gd = (pu, gu) if nd == nu else transl(sd)
G = gu[:, None] * gd[None, :]


def T(V):
    W = np.empty_like(V)
    W[np.ix_(pu, pd)] = G * V
    return W


ph = np.exp(-2j * np.pi * m / Lx)


def P(V):   # projector onto T = exp(i 2 pi m / Lx)
    W = V.copy(); X = V
    for n in range(1, Lx):
        X = T(X); W += ph ** n * X
    return W / Lx


def H(V):
    W = Ku @ V
    W += (Kd @ V.T).T
    W += U * D * V
    return W


rng = np.random.default_rng(0)
v = P(rng.standard_normal((len(su), len(sd))).astype(np.complex128)); v /= np.linalg.norm(v)
comm = np.linalg.norm(T(H(v)) - H(T(v)))
print(f"dim {len(su) * len(sd):.3e}, |[T,H]v| = {comm:.2e}, setup {time.time() - t0:.0f}s", file=sys.stderr, flush=True)
vold = np.zeros_like(v); beta = 0.0; al, be = [], []; Eold = 0.0
for it in range(1, 400):
    w = P(H(v))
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
res = dict(Lx=Lx, Ly=Ly, Nup=nu, Ndn=nd, U=U, A=A, m=m, E0=float(E[0]), E1=float(E[1]), comm=float(comm), iters=it,
           time=time.time() - t0)
print(json.dumps(res))
with open("data/ed/ed_flux_k.jsonl", "a") as f:
    f.write(json.dumps(res) + "\n")
