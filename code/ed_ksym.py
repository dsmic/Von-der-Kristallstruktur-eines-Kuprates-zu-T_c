"""Ground state in a real total-momentum sector (as ed_ksector.py, A=0) WITH eigenvector (two-pass Lanczos), then its
eigenvalues under point-group operations and spin flip:  <v| g |v>  for  g = C4 (90 deg rotation), Mx (x -> -x),
Md (x <-> y), and spin flip F (up <-> down, only for Nup = Ndn).
Purpose: why does the translation-invariant singlet-pair NQS fail on 4x4 7+7 U=8 (works on 5+5)? Check whether the K=0
ground state has S odd or a point-group character a product of identical singlet pairs cannot have.
Fermion convention: states = ascending products of c+ (site order), up string left of down string (as ed_flux.py).
Spin flip sign: compare with a known singlet (e.g. 5+5 closed shell); only the relative value matters.
Usage: python code/ed_ksym.py Lx Ly Nup Ndn U kx ky [--save vec.npy] [--irrep A1|A2|B1|B2]   -> JSON line appended to data/ed/ed_ksym.jsonl
"""
import json
import os
import sys
import time

import numpy as np
import scipy.linalg as sl

sys.path.insert(0, os.path.dirname(__file__))
from ed_flux import basis, hop_matrices  # noqa: E402

args = [a for a in sys.argv[1:] if not a.startswith("--")]
save = sys.argv[sys.argv.index("--save") + 1] if "--save" in sys.argv else None
if save:
    args.remove(save)
irrep = sys.argv[sys.argv.index("--irrep") + 1] if "--irrep" in sys.argv else None   # A1/A2/B1/B2 of C4v (Lx = Ly)
if irrep:
    args.remove(irrep)
Lx, Ly, nu, nd = map(int, args[0:4]); U = float(args[4]); kx, ky = map(int, args[5:7])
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


def perm_tables(states, tau):
    """index of g|s> and fermion sign for the site permutation i -> tau[i]."""
    idx = np.empty(len(states), np.int64); sg = np.empty(len(states), np.int8)
    for k, s in enumerate(states):
        m = [tau[i] for i in range(ns) if (int(s) >> i) & 1]
        inv = sum(1 for p in range(len(m)) for q in range(p + 1, len(m)) if m[p] > m[q])
        idx[k] = np.searchsorted(states, sum(1 << j for j in m)); sg[k] = -1 if inv % 2 else 1
    return idx, sg


def site(x, y):
    return (x % Lx) + Lx * (y % Ly)


def tables(tau):
    iu, gu = perm_tables(su, tau)
    idn, gd = (iu, gu) if nd == nu else perm_tables(sd, tau)
    return iu, gu, idn, gd


def apply(tb, V):   # (g V)[g a, g b] = s_a s_b V[a, b]
    iu, gu, idn, gd = tb
    W = np.empty_like(V)
    W[np.ix_(iu, idn)] = (gu[:, None] * gd[None, :]) * V
    return W


T = []
for rx in range(Lx):
    for ry in range(Ly):
        T.append((tables([site(i % Lx + rx, i // Lx + ry) for i in range(ns)]), (-1) ** (kx * rx + ky * ry)))
print(f"dim {len(su) * len(sd):.3e}, tables {time.time() - t0:.0f}s", file=sys.stderr, flush=True)


def projK(V):
    W = np.zeros_like(V)
    for tb, ph in T:
        iu, gu, idn, gd = tb
        W[np.ix_(iu, idn)] += ph * (gu[:, None] * gd[None, :]) * V
    return W / len(T)


G = []   # C4v elements C4^n Mx^m with characters of the chosen irrep (only with --irrep; commutes with K = 0, (pi,pi))
if irrep:
    r4 = [site(-(i // Lx), i % Lx) for i in range(ns)]; mx = [site(-(i % Lx), i // Lx) for i in range(ns)]
    for m in range(2):
        for n in range(4):
            tau = list(range(ns))
            for _ in range(m):
                tau = [mx[i] for i in tau]
            for _ in range(n):
                tau = [r4[i] for i in tau]
            chi = {"A1": 1, "A2": (-1) ** m, "B1": (-1) ** n, "B2": (-1) ** (n + m)}[irrep]
            G.append((tables(tau), chi))


def proj(V):
    W = projK(V)
    if not G:
        return W
    X = np.zeros_like(W)
    for tb, chi in G:
        X += chi * apply(tb, W)
    return X / len(G)


def H(V):
    W = Ku @ V
    W += (Kd @ V.T).T
    W += U * D * V
    return W


def lanczos(nit, coef=None):
    """pass 1 (coef None): tridiagonal coefficients; pass 2: accumulate the ground-state vector with coefficients coef."""
    rng = np.random.default_rng(0)
    v = proj(rng.standard_normal((len(su), len(sd)))); v /= np.linalg.norm(v)
    vold = np.zeros_like(v); beta = 0.0; al, be = [], []
    x = None if coef is None else coef[0] * v
    Eold = 0.0
    for it in range(1, nit + 1):
        w = proj(H(v))
        alpha = np.vdot(v, w).real
        w -= alpha * v + beta * vold
        al.append(alpha)
        beta = np.linalg.norm(w); be.append(beta)
        vold, v = v, w / beta
        del w
        if coef is not None:
            if it < len(coef):
                x += coef[it] * v
            else:
                break
        elif it % 10 == 0:
            E = sl.eigh_tridiagonal(np.array(al), np.array(be[:-1]), eigvals_only=True, select="i", select_range=(0, 1))
            print(f"it {it}: E0={E[0]:.12f} E1={E[1]:.12f} ({time.time() - t0:.0f}s)", file=sys.stderr, flush=True)
            if abs(E[0] - Eold) < 1e-11:
                break
            Eold = E[0]
    return al, be, x


al, be, _ = lanczos(500)
w_, U_ = sl.eigh_tridiagonal(np.array(al), np.array(be[:-1]), select="i", select_range=(0, 1))
_, _, v = lanczos(len(al), U_[:, 0])
v /= np.linalg.norm(v)
Hv = proj(H(v))
E = float(np.vdot(v, Hv).real); res_norm = float(np.linalg.norm(Hv - E * v))
print(f"eigenvector: E={E:.12f} residual {res_norm:.2e} ({time.time() - t0:.0f}s)", file=sys.stderr, flush=True)

ops = {
    "C4": [site(-(i // Lx), i % Lx) for i in range(ns)],     # (x, y) -> (-y, x)
    "Mx": [site(-(i % Lx), i // Lx) for i in range(ns)],     # (x, y) -> (-x, y)
    "Md": [site(i // Lx, i % Lx) for i in range(ns)],        # (x, y) -> (y, x)   (Lx = Ly only)
}
sym = {}
for name, tau in ops.items():
    if name in ("C4", "Md") and Lx != Ly:
        continue
    sym[name] = float(np.vdot(v, apply(tables(tau), v)).real)
if nu == nd:   # spin flip: |a_up b_dn> -> |b_up a_dn>, reordering sign (-1)^(nu*nd)
    sym["F"] = float((-1) ** (nu * nd) * np.vdot(v, v.T).real)
res = dict(Lx=Lx, Ly=Ly, Nup=nu, Ndn=nd, U=U, K=[kx, ky], irrep=irrep, E0=E, E1=float(w_[1]), residual=res_norm, sym=sym, iters=len(al),
           time=time.time() - t0)
print(json.dumps(res))
with open(os.path.join(os.path.dirname(__file__), "..", "data/ed/ed_ksym.jsonl"), "a") as f:
    f.write(json.dumps(res) + "\n")
if save:
    np.save(save, v)
