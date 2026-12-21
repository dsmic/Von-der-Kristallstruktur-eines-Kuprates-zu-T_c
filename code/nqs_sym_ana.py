"""Symmetry eigenvalues and ED overlap of a trained NQS state from nqs_sbp.py --symdump.
  <g> = E_{x~|psi|^2}[ s_g(x) psi*(g x) / psi*(x) ],  g|x> = s_g(x) |g x>  (fermion sign of the site permutation, per spin block;
  spin flip: (-1)^(Nup Ndn)), same conventions as code/ed_ksym.py.
  Fidelity with an ED vector phi (ed_ksym.py --save):  F = |E[phi/psi]|^2 / E[|phi/psi|^2].
Usage: python code/nqs_sym_ana.py tag_sym.npz Nup Ndn [ed_vec.npy]
"""
import sys

import numpy as np

d = np.load(sys.argv[1]); nu, nd = int(sys.argv[2]), int(sys.argv[3])
X = np.asarray(d["x"]).round().astype(np.int64); Lx, Ly = int(d["Lx"]), int(d["Ly"]); Ns = Lx * Ly
lp = d["lp"]


def site(x, y):
    return (x % Lx) + Lx * (y % Ly)


taus = {"C4": [site(-(i // Lx), i % Lx) for i in range(Ns)], "Mx": [site(-(i % Lx), i // Lx) for i in range(Ns)],
        "Md": [site(i // Lx, i % Lx) for i in range(Ns)]}


def sign(occ, tau):   # occ: (n, Ns) 0/1; parity of the mapped ascending list
    s = np.ones(len(occ), np.int64)
    for k, row in enumerate(occ):
        m = [tau[i] for i in np.nonzero(row)[0]]
        inv = sum(1 for p in range(len(m)) for q in range(p + 1, len(m)) if m[p] > m[q])
        s[k] = -1 if inv % 2 else 1
    return s


def est(v):
    v = np.asarray(v)
    nb = 16; b = v[: len(v) // nb * nb].reshape(nb, -1).mean(1)
    return v.mean(), b.std() / np.sqrt(nb)


print(f"{sys.argv[1]}: {len(X)} samples")
for name, tau in taus.items():
    if "lp_" + name not in d:
        continue
    s = sign(X[:, :Ns], tau) * sign(X[:, Ns:], tau)
    m, e = est(s * np.exp(np.conj(d["lp_" + name]) - np.conj(lp)))
    print(f"  <{name}> = {m.real:+.4f} {m.imag:+.4f}i  (+-{e:.4f})")
if "lp_F" in d:
    m, e = est((-1) ** (nu * nd) * np.exp(np.conj(d["lp_F"]) - np.conj(lp)))
    print(f"  <F>  = {m.real:+.4f} {m.imag:+.4f}i  (+-{e:.4f})")
if len(sys.argv) > 4:
    phi = np.load(sys.argv[4], mmap_mode="r")
    from itertools import combinations
    su = np.array(sorted(sum(1 << i for i in c) for c in combinations(range(Ns), nu)), np.int64)
    sd = su if nd == nu else np.array(sorted(sum(1 << i for i in c) for c in combinations(range(Ns), nd)), np.int64)
    w = 1 << np.arange(Ns)
    ia = np.searchsorted(su, X[:, :Ns] @ w); ib = np.searchsorted(sd, X[:, Ns:] @ w)
    ph = np.array([phi[i, j] for i, j in zip(ia, ib)])
    r = ph / np.exp(lp)
    F = abs(r.mean()) ** 2 / (abs(r) ** 2).mean()
    print(f"  fidelity with ED vector: {F:.4f}   (|phi|^2 weight on the samples: mean |phi/psi|^2 = {(abs(r) ** 2).mean():.3e})")
