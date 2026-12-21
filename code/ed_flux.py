"""Exact diagonalization of the attractive Hubbard model on a periodic Lx x Ly cluster with a charge twist.

H = -t sum_<ij>,s (e^{iA} c+_{j s} c_{i s} + h.c.) [x bonds carry phase A, y bonds none] + U sum_i n_iu n_id
Matrix-free: the state is V[a, b] (a = up configuration, b = down configuration), so
H V = K_up V + V K_dn^T + U * D o V with D[a, b] = popcount(a & b).
Stiffness (same convention as code/smoqy_read.py, KT criterion rho_s = 2T/pi):
rho_s0 = E''(A) / (4 N), A = phase per x bond (twist phi = Lx A); also <-k_x> per site and Lambda = <-k_x> - 4 rho_s.

Usage: python code/ed_flux.py Lx Ly Nup Ndn U [A1,A2,...]   -> prints a JSON line, appends to data/ed/ed_flux.jsonl
"""
import itertools
import json
import os
import sys
import time

import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import LinearOperator, eigsh


def basis(ns, n):
    return np.array(sorted(sum(1 << i for i in c) for c in itertools.combinations(range(ns), n)), dtype=np.int64)


def hop_matrices(Lx, Ly, states):
    """Sparse one-spin hopping matrices Kx_fwd (c+_{i+x} c_i summed) and Ky (both directions, real), coefficient 1."""
    ns = Lx * Ly
    idx = {s: k for k, s in enumerate(states)}
    out = {}
    for name, d in (("x", (1, 0)), ("y", (0, 1))):
        rows, cols, vals = [], [], []
        for x in range(Lx):
            for y in range(Ly):
                i = x + Lx * y; j = (x + d[0]) % Lx + Lx * ((y + d[1]) % Ly)
                lo, hi = min(i, j), max(i, j)
                mask_between = ((1 << hi) - 1) ^ ((1 << (lo + 1)) - 1)
                for k, s in enumerate(states):   # c+_j c_i
                    if (s >> i) & 1 and not (s >> j) & 1:
                        t = s ^ (1 << i) ^ (1 << j)
                        sign = -1 if bin(s & mask_between).count("1") % 2 else 1
                        rows.append(idx[t]); cols.append(k); vals.append(sign)
        out[name] = sp.csr_matrix((vals, (rows, cols)), shape=(len(states),) * 2, dtype=float)
    return out["x"], out["y"]


def ground(Lx, Ly, nu, nd, U, A, k=1, t=1.0):
    ns = Lx * Ly
    su, sd = basis(ns, nu), basis(ns, nd)
    Xu, Yu = hop_matrices(Lx, Ly, su)
    Xd, Yd = (Xu, Yu) if nd == nu else hop_matrices(Lx, Ly, sd)
    D = np.array([[bin(a & b).count("1") for b in sd] for a in su], dtype=float)

    def K(X, Y):
        Kx = -t * (np.exp(1j * A) * X + np.exp(-1j * A) * X.T)
        Ky = -t * (Y + Y.T)
        return Kx.tocsr(), Ky.tocsr()

    Kxu, Kyu = K(Xu, Yu); Kxd, Kyd = K(Xd, Yd)
    Ku, Kd = (Kxu + Kyu).tocsr(), (Kxd + Kyd).tocsr()
    real = abs(A) < 1e-15
    dt = float if real else complex
    if real:
        Ku, Kd = Ku.real, Kd.real
    KdT = Kd.T.tocsr()
    shp = (len(su), len(sd))

    def mv(v):
        V = v.reshape(shp)
        return (Ku @ V + (KdT.T @ V.T).T + U * D * V).ravel()

    op = LinearOperator((shp[0] * shp[1],) * 2, matvec=mv, dtype=dt)
    w, v = eigsh(op, k=k, which="SA", tol=float(os.environ.get("ED_TOL", 1e-12)), ncv=int(os.environ.get("ED_NCV", max(20, 3 * k + 10))))   # ED_NCV: fewer Lanczos vectors for large sectors (RAM)
    o = np.argsort(w); w, v = w[o], v[:, o]
    V = v[:, 0].reshape(shp)
    ekx = (np.vdot(V, Kxu @ V) + np.vdot(V.T, Kxd @ V.T)).real / ns
    eky = (np.vdot(V, Kyu @ V) + np.vdot(V.T, Kyd @ V.T)).real / ns
    docc = float(np.sum(D * abs(V) ** 2) / ns)
    return w, ekx, eky, docc


if __name__ == "__main__":
    Lx, Ly, nu, nd = map(int, sys.argv[1:5]); U = float(sys.argv[5])
    As = [float(a) for a in sys.argv[6].split(",")] if len(sys.argv) > 6 else [0.0]
    ns = Lx * Ly; res = dict(Lx=Lx, Ly=Ly, Nup=nu, Ndn=nd, U=U, E={})
    for A in As:
        t0 = time.time()
        w, ekx, eky, docc = ground(Lx, Ly, nu, nd, U, A, k=3 if A == 0 else 1)
        res["E"][str(A)] = float(w[0])
        if A == 0:
            res.update(E_low=w.tolist(), kin_x=-ekx, kin_y=-eky, docc=docc)
        print(f"A={A}: E={w[0]:.10f} ({time.time() - t0:.0f}s)", file=sys.stderr)
    if len(As) >= 3:   # fit E(A) = E0 + a A^2 + b A^4 over the given A values (symmetric in A)
        a_ = np.array(As); e = np.array([res["E"][str(A)] for A in As])
        M = np.stack([np.ones_like(a_), a_ ** 2, a_ ** 4], 1)
        c = np.linalg.lstsq(M, e, rcond=None)[0]
        res["rho_s0"] = float(2 * c[1] / (4 * ns))
        res["Lambda0"] = res["kin_x"] - 4 * res["rho_s0"]
    os.makedirs("data/ed", exist_ok=True)
    print(json.dumps(res))
    with open("data/ed/ed_flux.jsonl", "a") as f:
        f.write(json.dumps(res) + "\n")
