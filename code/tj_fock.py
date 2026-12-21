"""t-J model in the Fock basis of code/sign_fock.py, and a spatial reflection-positivity test.

H = -t sum_<ij>,s P (c+_is c_js + h.c.) P + J sum_<ij> (S_i.S_j - n_i n_j / 4)
Basis: (A, B) = (up bitmask, down bitmask) with A & B == 0; operator order: all up (site order) left of all
down (site order), as in sign_fock.py. Checked against the t-J tutorial (4x4, J=0.4):
E(0) = -7.691393, E(1) = -9.013627, E(2) = -10.683920.

Reflection test (candidate Theta = mirror x -> Lx-1-x through bond centres  x  spin flip  x  complex conj.):
  halves L = {x < Lx/2}, R = {x >= Lx/2}; write |psi> = sum W[a, b] |a>_L |b>_R (fermionic tensor order L, R),
  relabel the R state b by the L state g = Theta(b):  M[a, g] = W[a, b] * sign.
  Lieb-type positivity would need M positive semidefinite (up to a sign per quantum-number block, allowed as
  convention). Theta conserves particle number, so M is "diagonal" only where N_L = N_R; any weight with
  N_L != N_R is structurally incompatible with M >= 0.
  Control: undoped Heisenberg (N_L = N_R always), where reflection positivity is expected (Dyson-Lieb-Simon).

Usage: python code/tj_fock.py [J]   -> data/tj_reflection.jsonl
"""
import itertools
import json
import os
import sys

import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import eigsh

sys.path.insert(0, os.path.dirname(__file__))
from sign_fock import bonds_square  # noqa: E402

def pc(x):
    return np.bitwise_count(x).astype(np.int64)


def tj_basis(Ns, Nu, Nd):
    keys = []
    for up in itertools.combinations(range(Ns), Nu):
        a = sum(1 << k for k in up)
        free = [k for k in range(Ns) if k not in up]
        for dn in itertools.combinations(free, Nd):
            keys.append(a | (sum(1 << k for k in dn) << Ns))
    keys = np.array(sorted(keys), dtype=np.int64)
    return keys


def between(i, j):
    lo, hi = min(i, j), max(i, j)
    return ((1 << hi) - 1) ^ ((1 << (lo + 1)) - 1)


def tj_hamiltonian(Lx, Ly, Nu, Nd, t=1.0, J=0.4):
    Ns = Lx * Ly
    keys = tj_basis(Ns, Nu, Nd)
    full = (1 << Ns) - 1
    A = keys & full; B = keys >> Ns
    n = len(keys); col = np.arange(n)
    rows, cols, vals = [], [], []
    diag = np.zeros(n)

    def add(mask, newkeys, v):
        idx = np.searchsorted(keys, newkeys[mask])
        assert np.all(keys[idx] == newkeys[mask])
        rows.append(idx); cols.append(col[mask]); vals.append(v[mask] if np.ndim(v) else np.full(mask.sum(), v))

    for i, j in bonds_square(Lx, Ly):
        bm = between(i, j); bi, bj = 1 << i, 1 << j
        occ = A | B
        for s, d in ((i, j), (j, i)):
            empty_d = ((occ >> d) & 1) == 0
            # up hop s -> d
            m = (((A >> s) & 1) == 1) & empty_d
            sg = 1 - 2 * (pc(A & bm) & 1)
            add(m, (A ^ (1 << s) ^ (1 << d)) | (B << Ns), -t * sg.astype(float))
            # down hop s -> d
            m = (((B >> s) & 1) == 1) & empty_d
            sg = 1 - 2 * (pc(B & bm) & 1)
            add(m, A | ((B ^ (1 << s) ^ (1 << d)) << Ns), -t * sg.astype(float))
        # exchange: S+_p S-_q = -(c+_pu c_qu)(c+_qd c_pd), p has down, q has up
        for p, q in ((i, j), (j, i)):
            m = (((B >> p) & 1) == 1) & (((A >> q) & 1) == 1)
            su = 1 - 2 * (pc(A & bm) & 1); sd = 1 - 2 * (pc(B & bm) & 1)
            newA = A ^ (1 << q) ^ (1 << p); newB = B ^ (1 << p) ^ (1 << q)
            add(m, newA | (newB << Ns), -(J / 2) * (su * sd).astype(float))
        anti = ((((A >> i) & 1) & ((B >> j) & 1)) | (((B >> i) & 1) & ((A >> j) & 1))).astype(bool)
        diag[anti] += -J / 2
    H = sp.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(n, n))
    return keys, H + sp.diags(diag)


def translations(Lx, Ly):
    for dx in range(Lx):
        for dy in range(Ly):
            yield [((i % Lx + dx) % Lx) + Lx * ((i // Lx + dy) % Ly) for i in range(Lx * Ly)]


def perm_sign_bits(mask, f, Ns):
    """parity of sorting [f(i) for occupied i ascending]."""
    occ = [i for i in range(Ns) if (mask >> i) & 1]
    img = [f[i] for i in occ]
    inv = sum(1 for a in range(len(img)) for b in range(a + 1, len(img)) if img[a] > img[b])
    return sum(1 << k for k in img), (-1) ** inv


def apply_site_perm(keys, psi, f, Ns):
    full = (1 << Ns) - 1
    out = np.zeros_like(psi)
    for k, (key, amp) in enumerate(zip(keys, psi)):
        a, sa = perm_sign_bits(int(key) & full, f, Ns)
        b, sb = perm_sign_bits(int(key) >> Ns, f, Ns)
        out[np.searchsorted(keys, a | (b << Ns))] += sa * sb * amp
    return out


def reflection_matrix(keys, psi, Lx, Ly):
    """M[a, g] with a = (up_L, dn_L), g = Theta(b) as L-state; returns dict of blocks and weights."""
    Ns = Lx * Ly; full = (1 << Ns) - 1
    Lset = [i for i in range(Ns) if (i % Lx) < Lx // 2]
    Lmask = sum(1 << i for i in Lset); Rmask = full ^ Lmask
    r = [(Lx - 1 - (i % Lx)) + Lx * (i // Lx) for i in range(Ns)]
    entries = {}
    w_compat = w_tot = 0.0
    for key, amp in zip(keys, psi):
        key = int(key); A, B = key & full, key >> Ns
        uL, dL, uR, dR = A & Lmask, B & Lmask, A & Rmask, B & Rmask
        # reorder [up all][dn all] -> [upL][dnL][upR][dnR]
        inv = 0
        for jj in range(Ns):
            if (uL >> jj) & 1:
                inv += bin(uR & ((1 << jj) - 1)).count("1")
            if (dL >> jj) & 1:
                inv += bin(dR & ((1 << jj) - 1)).count("1")
        inv += bin(uR).count("1") * bin(dL).count("1")
        s = (-1) ** inv
        # Theta(b): up at k -> down at r(k), down at k -> up at r(k); (spin-flip phases are per block)
        g_dn, s1 = perm_sign_bits(uR, r, Ns)
        g_up, s2 = perm_sign_bits(dR, r, Ns)
        s3 = (-1) ** (bin(uR).count("1") * bin(dR).count("1"))     # move up block in front of down block
        val = s * s1 * s2 * s3 * amp
        nL = bin(uL).count("1") + bin(dL).count("1"); nR = bin(uR).count("1") + bin(dR).count("1")
        w_tot += amp ** 2
        if nL == nR:
            w_compat += amp ** 2
            qa = (bin(uL).count("1"), bin(dL).count("1")); qg = (bin(g_up).count("1"), bin(g_dn).count("1"))
            entries.setdefault((qa, qg), {})[(uL | (dL << Ns), g_up | (g_dn << Ns))] = val
    return entries, w_compat / w_tot


def block_test(entries):
    """negative spectral weight per diagonal block (qa == qg) with the better global sign per block,
    plus weight in off-diagonal blocks (qa != qg) that must vanish for M >= 0."""
    neg = tot = off = 0.0; asym_max = 0.0
    for (qa, qg), d in entries.items():
        if qa != qg:
            off += sum(v ** 2 for v in d.values()); continue
        ra = sorted({k[0] for k in d} | {k[1] for k in d}); ix = {s: n for n, s in enumerate(ra)}
        Mb = np.zeros((len(ra), len(ra)))
        for (a, g), v in d.items():
            Mb[ix[a], ix[g]] = v
        asym_max = max(asym_max, np.abs(Mb - Mb.T).max() / max(np.abs(Mb).max(), 1e-300))
        lam = np.linalg.eigvalsh((Mb + Mb.T) / 2)
        if lam.sum() < 0:
            lam = -lam
        neg += np.abs(lam[lam < 0]).sum(); tot += np.abs(lam).sum()
    return dict(neg_spectral_weight=neg / tot if tot else float("nan"), offblock_weight=off, asym_max=asym_max)


if __name__ == "__main__":
    J = float(sys.argv[1]) if len(sys.argv) > 1 else 0.4
    Lx = Ly = 4; Ns = 16
    out = open("data/tj_reflection.jsonl", "w")
    for nh, (Nu, Nd), kev in ((0, (8, 8), 1), (1, (8, 7), 1), (2, (7, 7), 4)):
        keys, H = tj_hamiltonian(Lx, Ly, Nu, Nd, J=J)
        w, v = eigsh(H, k=kev, which="SA", tol=1e-12)
        o = np.argsort(w); w, v = w[o], v[:, o]
        print(f"holes={nh}: dim={len(keys)}  lowest E = {np.round(w, 6)}", flush=True)
        if nh == 1:
            continue
        ndeg = int(np.sum(w < w[0] + 1e-7))
        V = v[:, :ndeg]
        # k = 0 projection within the ground-state manifold
        P0 = np.zeros_like(V)
        for f in translations(Lx, Ly):
            for c in range(ndeg):
                P0[:, c] += apply_site_perm(keys, V[:, c], f, Ns)
        P0 /= Lx * Ly
        u, sv, _ = np.linalg.svd(P0, full_matrices=False)
        psi = u[:, 0]
        print(f"  degeneracy {ndeg}; k=0 component found (singular value {sv[0]:.3f})", flush=True)
        entries, wc = reflection_matrix(keys, psi, Lx, Ly)
        bt = block_test(entries)
        # minimum over the whole ground-state manifold of the weight with N_L == N_R
        if ndeg > 1:
            G = np.zeros((ndeg, ndeg))
            Lmask = sum(1 << i for i in range(Ns) if (i % Lx) < Lx // 2)
            full = (1 << Ns) - 1
            nL = pc((keys & full) & Lmask) + pc((keys >> Ns) & Lmask)
            sel = nL == (Nu + Nd) // 2
            G = V[sel].T @ V[sel]
            wc_min = float(np.linalg.eigvalsh(G).min()); wc_max = float(np.linalg.eigvalsh(G).max())
        else:
            wc_min = wc_max = wc
        r = dict(holes=nh, J=J, E=float(w[0]), degeneracy=ndeg, weight_NL_eq_NR=wc,
                 weight_NL_eq_NR_manifold=[wc_min, wc_max], **bt)
        out.write(json.dumps(r) + "\n"); out.flush()
        print(f"  weight with N_L = N_R: {wc:.4f} (manifold range {wc_min:.4f}..{wc_max:.4f}); "
              f"diag blocks: neg. spectral weight {bt['neg_spectral_weight']:.3e}, "
              f"off-block weight {bt['offblock_weight']:.3e}, max asym {bt['asym_max']:.1e}", flush=True)
