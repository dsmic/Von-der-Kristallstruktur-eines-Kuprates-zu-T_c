"""Lowest energy in a fixed total-momentum sector (real sectors only: K components 0 or pi), plain Lanczos
with the start vector and every Lanczos vector re-projected onto the sector. Same Hamiltonian as ed_lanczos.py (A=0).
Usage: python code/ed_ksector.py Lx Ly Nup Ndn U kx ky   (K = (pi*kx, pi*ky), kx, ky in {0,1})
Question behind it: is the 4x4 14e U=8 ground state at K=0 (the only sector f(i-j) pairing can represent)?
"""
import json
import os
import sys
import time

import numpy as np
import scipy.linalg as sl

sys.path.insert(0, os.path.dirname(__file__))
from ed_flux import basis, hop_matrices  # noqa: E402

Lx, Ly, nu, nd = map(int, sys.argv[1:5]); U = float(sys.argv[5]); kx, ky = map(int, sys.argv[6:8])
ns = Lx * Ly; t0 = time.time()
su, sd = basis(ns, nu), basis(ns, nd)
Xu, Yu = hop_matrices(Lx, Ly, su)
Xd, Yd = (Xu, Yu) if nd == nu else hop_matrices(Lx, Ly, sd)
Ku = (-(Xu + Xu.T) - (Yu + Yu.T)).real.tocsr()
Kd = (-(Xd + Xd.T) - (Yd + Yd.T)).real.tocsr()
cnt = np.array([bin(int(x)).count("1") for x in range(1 << 16)], np.int8)
D = np.empty((len(su), len(sd)), np.int8)
for k, a_ in enumerate(su):
    D[k] = cnt[(a_ & sd) & 0xFFFF] + cnt[((a_ & sd) >> 16) & 0xFFFF]


def trans_tables(states, rx, ry):
    """index of T|s> and fermion sign, T: site (x,y) -> (x+rx, y+ry), states = ascending products of c+."""
    tau = [((i % Lx + rx) % Lx) + Lx * ((i // Lx + ry) % Ly) for i in range(ns)]
    idx = np.empty(len(states), np.int64); sg = np.empty(len(states), np.int8)
    for k, s in enumerate(states):
        m = [tau[i] for i in range(ns) if (int(s) >> i) & 1]
        inv = sum(1 for p in range(len(m)) for q in range(p + 1, len(m)) if m[p] > m[q])
        idx[k] = np.searchsorted(states, sum(1 << j for j in m)); sg[k] = -1 if inv % 2 else 1
    return idx, sg


T = []
for rx in range(Lx):
    for ry in range(Ly):
        iu, gu = trans_tables(su, rx, ry)
        idn, gd = (iu, gu) if nd == nu else trans_tables(sd, rx, ry)
        T.append((iu, gu, idn, gd, (-1) ** (kx * rx + ky * ry)))   # e^{-iK.R}, real for K in {0,pi}^2
print(f"dim {len(su) * len(sd):.3e}, tables {time.time() - t0:.0f}s", file=sys.stderr, flush=True)


def proj(V):
    W = np.zeros_like(V)
    for iu, gu, idn, gd, ph in T:   # W[T a, T b] += ph s_a s_b V[a, b]
        W[np.ix_(iu, idn)] += ph * (gu[:, None] * gd[None, :]) * V
    return W / len(T)


def H(V):
    W = Ku @ V
    W += (Kd @ V.T).T
    W += U * D * V
    return W


rng = np.random.default_rng(0)
v = proj(rng.standard_normal((len(su), len(sd)))); v /= np.linalg.norm(v)
vold = np.zeros_like(v); beta = 0.0; al, be = [], []; Eold = 0.0
for it in range(1, 400):
    w = proj(H(v))
    alpha = np.vdot(v, w).real
    w -= alpha * v + beta * vold
    al.append(alpha)
    beta = np.linalg.norm(w); be.append(beta)
    vold, v = v, w / beta
    del w
    if it % 10 == 0:
        E = sl.eigh_tridiagonal(np.array(al), np.array(be[:-1]), eigvals_only=True, select="i", select_range=(0, 1))
        print(f"it {it}: E0={E[0]:.12f} E1={E[1]:.12f} ({time.time() - t0:.0f}s)", file=sys.stderr, flush=True)
        if abs(E[0] - Eold) < 1e-10:
            break
        Eold = E[0]
res = dict(Lx=Lx, Ly=Ly, Nup=nu, Ndn=nd, U=U, K=[kx, ky], E0=float(E[0]), E1=float(E[1]), iters=it, time=time.time() - t0)
print(json.dumps(res))
with open("data/ed/ed_ksector.jsonl", "a") as f:
    f.write(json.dumps(res) + "\n")
