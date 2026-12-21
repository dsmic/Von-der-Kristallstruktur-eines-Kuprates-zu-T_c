"""Configuration-space (Fock basis) sign problem of the attractive Hubbard model.

Compares H with |H| (all off-diagonal elements replaced by -|H_fi|, diagonal unchanged), as in the
t-J tutorial (S3: E(H) >= E(|H|), equality iff no frustrated loop). |H| is the same model with
hard-core bosons instead of fermions for each spin species.

  Delta = E0(H) - E0(|H|)               ground-state frustration cost in the Fock basis
  <sign>_WL(beta) = Z(H) / Z(|H|)        average sign of a world-line / SSE / worm algorithm in this basis

H = -t sum_<ij>,s (c+_is c_js + h.c.) + U sum_i n_iu n_id   (canonical sector, mu irrelevant; the
ph-symmetric form of the interaction only shifts E by a constant that is the same for H and |H|).

H acts on V[a, b] (a: up configuration, b: down configuration) as  T_up V + V T_dn^T + D * V.

Usage: python code/sign_fock.py   -> data/sign_fock.jsonl, data/sign_fock.png
"""
import itertools
import json
import os
import sys

import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import LinearOperator, eigsh


def bonds_square(Lx, Ly):
    b = set()
    for x in range(Lx):
        for y in range(Ly):
            i = x + Lx * y
            for j in (((x + 1) % Lx) + Lx * y, x + Lx * ((y + 1) % Ly)):
                if i != j:
                    b.add((min(i, j), max(i, j)))
    return sorted(b)


def species_basis(Ns, N):
    states = [sum(1 << k for k in c) for c in itertools.combinations(range(Ns), N)]
    return np.array(states, dtype=np.int64), {s: k for k, s in enumerate(states)}


def hopping(Ns, N, bonds, t=1.0):
    """Single-species hopping matrix with fermion signs (sites ordered 0..Ns-1)."""
    states, idx = species_basis(Ns, N)
    r, c, v = [], [], []
    for a, s in enumerate(states):
        for i, j in bonds:
            for src, dst in ((i, j), (j, i)):
                if (s >> src) & 1 and not (s >> dst) & 1:
                    lo, hi = min(src, dst), max(src, dst)
                    between = bin(s & (((1 << hi) - 1) ^ ((1 << (lo + 1)) - 1))).count("1")
                    s2 = s ^ (1 << src) ^ (1 << dst)
                    r.append(idx[s2]); c.append(a); v.append(-t * (-1) ** between)
    n = len(states)
    return states, sp.csr_matrix((v, (r, c)), shape=(n, n))


class Model:
    def __init__(self, Lx, Ly, Nu, Nd, U):
        Ns = Lx * Ly
        b = bonds_square(Lx, Ly)
        su, self.Tu = hopping(Ns, Nu, b)
        sd, self.Td = hopping(Ns, Nd, b)
        self.Tu_abs = self.Tu.copy(); self.Tu_abs.data = -np.abs(self.Tu_abs.data)
        self.Td_abs = self.Td.copy(); self.Td_abs.data = -np.abs(self.Td_abs.data)
        pop = np.vectorize(lambda x: bin(int(x)).count("1"))
        self.D = U * pop(su[:, None] & sd[None, :]).astype(float)
        self.shape = (len(su), len(sd))

    def op(self, absolute=False):
        Tu, Td = (self.Tu_abs, self.Td_abs) if absolute else (self.Tu, self.Td)
        TdT = Td.T.tocsr(); D = self.D; shp = self.shape; n = shp[0] * shp[1]

        def mv(v):
            V = v.reshape(shp)
            return (Tu @ V + (TdT.T @ V.T).T + D * V).ravel()
        return LinearOperator((n, n), matvec=mv, dtype=float)

    def dense(self, absolute=False):
        Tu, Td = (self.Tu_abs, self.Td_abs) if absolute else (self.Tu, self.Td)
        Iu, Id = sp.identity(self.shape[0]), sp.identity(self.shape[1])
        H = sp.kron(Tu, Id) + sp.kron(Iu, Td) + sp.diags(self.D.ravel())
        return H.toarray()


def e0(op):
    return float(eigsh(op, k=1, which="SA", tol=1e-10)[0][0])


if __name__ == "__main__":
    out = open("data/sign_fock.jsonl", "w")
    res = []
    L = 4
    # 1) ground-state frustration cost Delta(U, N) on 4x4
    for Nu in (1, 2, 3, 4):
        for U in (0.0, -2.0, -4.0, -8.0, -16.0, -32.0):
            m = Model(L, L, Nu, Nu, U)
            EH, EA = e0(m.op()), e0(m.op(True))
            r = dict(kind="gs", L=L, Nu=Nu, Nd=Nu, n=2 * Nu / L**2, U=U, E_H=EH, E_abs=EA, Delta=EH - EA,
                     dim=m.shape[0] * m.shape[1])
            res.append(r); out.write(json.dumps(r) + "\n"); out.flush()
            print(f"4x4 N={Nu}+{Nu} (n={2*Nu/16:.3f}) U={U:6.1f}: E(H)={EH:10.5f} E(|H|)={EA:10.5f} "
                  f"Delta={EH-EA:9.5f}", flush=True)
    # 2) finite-T world-line sign <sign> = Z(H)/Z(|H|), 4x4 with 2+2 (dim 14400, full diagonalisation)
    betas = np.array([0.5, 1, 2, 3, 4, 6, 8, 10])
    for U in (0.0, -4.0, -8.0):
        m = Model(L, L, 2, 2, U)
        eH = np.linalg.eigvalsh(m.dense()); eA = np.linalg.eigvalsh(m.dense(True))
        e_ref = eA[0]
        for b in betas:
            lnZH = np.log(np.sum(np.exp(-b * (eH - e_ref)))); lnZA = np.log(np.sum(np.exp(-b * (eA - e_ref))))
            r = dict(kind="sign", L=L, Nu=2, Nd=2, U=U, beta=float(b), sign=float(np.exp(lnZH - lnZA)))
            res.append(r); out.write(json.dumps(r) + "\n"); out.flush()
            print(f"4x4 2+2 U={U:5.1f} beta={b:5.1f}: <sign>_WL = {r['sign']:.4f}", flush=True)
    out.close()
