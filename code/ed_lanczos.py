"""Ground-state energy only, plain Lanczos (no reorthogonalization, 3 vectors) for large sectors, e.g. 4x4 7up 7dn
(1.3e8 states, ~2 GB per complex vector). Same Hamiltonian and twist convention as code/ed_flux.py.
Usage: python code/ed_lanczos.py Lx Ly Nup Ndn U A   -> JSON line, appended to data/ed/ed_lanczos.jsonl
"""
import json
import os
import sys
import time

import numpy as np
import scipy.linalg as sl

sys.path.insert(0, os.path.dirname(__file__))
from ed_flux import basis, hop_matrices  # noqa: E402

Lx, Ly, nu, nd = map(int, sys.argv[1:5]); U = float(sys.argv[5]); A = float(sys.argv[6])
ns = Lx * Ly; t0 = time.time()
su, sd = basis(ns, nu), basis(ns, nd)
Xu, Yu = hop_matrices(Lx, Ly, su)
Xd, Yd = (Xu, Yu) if nd == nu else hop_matrices(Lx, Ly, sd)
Ku = (-(np.exp(1j * A) * Xu + np.exp(-1j * A) * Xu.T) - (Yu + Yu.T)).tocsr()
Kd = (-(np.exp(1j * A) * Xd + np.exp(-1j * A) * Xd.T) - (Yd + Yd.T)).tocsr()
if A == 0:
    Ku, Kd = Ku.real.tocsr(), Kd.real.tocsr()
KdT = Kd.T.tocsr()                      # V @ Kd^T computed as (Kd @ V^T)^T
cnt = np.array([bin(int(x)).count("1") for x in range(1 << 16)], np.int8)
D = np.empty((len(su), len(sd)), np.int8)
for k, a_ in enumerate(su):
    D[k] = cnt[(a_ & sd) & 0xFFFF] + cnt[((a_ & sd) >> 16) & 0xFFFF]
dt = np.float64 if A == 0 else np.complex128
print(f"dim {len(su)}x{len(sd)} = {len(su) * len(sd):.3e}, setup {time.time() - t0:.0f}s", file=sys.stderr, flush=True)


def H(V):
    W = Ku @ V
    W += (Kd @ V.T).T
    W += U * D * V
    return W


rng = np.random.default_rng(0)
v = rng.standard_normal((len(su), len(sd))).astype(dt); v /= np.linalg.norm(v)
vold = np.zeros_like(v); beta = 0.0; al, be = [], []; Eold = 0.0
for it in range(1, 400):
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
res = dict(Lx=Lx, Ly=Ly, Nup=nu, Ndn=nd, U=U, A=A, E0=float(E[0]), E1=float(E[1]), iters=it, time=time.time() - t0)
print(json.dumps(res))
os.makedirs("data/ed", exist_ok=True)
with open("data/ed/ed_lanczos.jsonl", "a") as f:
    f.write(json.dumps(res) + "\n")
