"""Grand-canonical finite-T exact diagonalisation of the attractive Hubbard model
on a small Lx x Ly torus, built with NetKet fermion operators (env NetKet).

H = -t sum_<ij>,s (c+_is c_js + h.c.) + U sum_i (n_iu - 1/2)(n_id - 1/2) - mu sum_i n_i

Bonds (i, i+x), (i, i+y) with PBC, deduplicated: for L = 2 in one direction there is
a single bond with hopping t, as in SmoQyDQMC (NOT eps_k = -2t cos k, which would be 2t).

Observables (per site, conventions as in code/free_ref.py and Paiva et al. 2004):
  n, docc = <n_u n_d>, E/N, kin_x = <-k_x>,
  Lambda_xx(q) = (1/N) int_0^beta dtau <j_x(q,tau) j_x(-q,0)>,  j_x(q) = sum_l e^{-iql} j_x(l)
  Ps = (1/N) <D+D + DD+>,  D+ = sum_i c+_iu c+_id
  chi_s = (beta/N) <(N_u - N_d)^2>/4   (uniform, S^z = (n_u - n_d)/2)
"""
import argparse
import json
import time

import numpy as np
import netket as nk



def build_sector(Lx, Ly, Nu, Nd, U, t=1.0):
    """Dense matrices of all needed operators in the (Nu, Nd) sector.
    NetKet orbital index: site i, spin down -> i, spin up -> i + N."""
    N = Lx * Ly
    hi = nk.hilbert.SpinOrbitalFermions(N, s=1 / 2, n_fermions_per_spin=(Nd, Nu))
    site = lambda x, y: (x % Lx) + Lx * (y % Ly)
    o = lambda i, s: i + (N if s > 0 else 0)
    # unique bonds: for L=2 in a direction SmoQyDQMC uses ONE bond with hopping t
    # (the PBC wrap does not add a second one); checked against SmoQy at U=0 on 4x2.
    def uniq(bs):
        seen, out = set(), []
        for b in bs:
            k = tuple(sorted(b))
            if k not in seen and b[0] != b[1]:
                seen.add(k); out.append(b)
        return out
    bonds_x = uniq([(site(x, y), site(x + 1, y)) for x in range(Lx) for y in range(Ly)])
    bonds_y = uniq([(site(x, y), site(x, y + 1)) for x in range(Lx) for y in range(Ly)])
    spins = (-1, 1)

    def op(terms, weights):
        if not terms:
            return np.zeros((hi.n_states, hi.n_states))
        A = nk.operator.FermionOperator2nd(hi, terms=terms, weights=weights)
        return A.to_sparse().toarray()

    def hop(i, j, s):  # c+_i c_j
        return ((o(i, s), 1), (o(j, s), 0))

    T, W = [], []
    for (i, j) in bonds_x + bonds_y:
        for s in spins:
            T += [hop(i, j, s), hop(j, i, s)]; W += [-t, -t]
    for i in range(N):
        # U (nu - 1/2)(nd - 1/2) = U nu nd - U/2 (nu + nd) + U/4
        T += [((o(i, 1), 1), (o(i, 1), 0), (o(i, -1), 1), (o(i, -1), 0)),
              ((o(i, 1), 1), (o(i, 1), 0)), ((o(i, -1), 1), (o(i, -1), 0))]
        W += [U, -U / 2, -U / 2]
    H = op(T, W) + np.eye(hi.n_states) * U * N / 4

    T, W = [], []
    for (i, j) in bonds_x:
        for s in spins:
            T += [hop(i, j, s), hop(j, i, s)]; W += [t, t]
    Kx = op(T, W)

    Dm = op([((o(i, 1), 1), (o(i, 1), 0), (o(i, -1), 1), (o(i, -1), 0)) for i in range(N)], [1.0] * N)

    T = [((o(i, 1), 1), (o(i, -1), 1), (o(j, -1), 0), (o(j, 1), 0)) for i in range(N) for j in range(N)]
    BB = op(T, [1.0] * len(T))

    # current j_x(l) = i t sum_s (c+_{l+x} c_l - c+_l c_{l+x}) on bond (l, l+x) = (i, j)
    jl = []
    for (i, j) in bonds_x:
        T, W = [], []
        for s in spins:
            T += [hop(j, i, s), hop(i, j, s)]; W += [1j * t, -1j * t]
        jl.append((i, op(T, W)))
    return hi, H, Kx, Dm, BB, jl


def run(Lx, Ly, U, mu, betas, t=1.0):
    """Stream over (Nu, Nd) sectors and accumulate all beta at once.
    Only q_L = (2pi/Lx, 0) and q_T = (0, 2pi/Ly) are evaluated for Lambda_xx
    (full q grid made the Lehmann sum too expensive on 4x2).
    Boltzmann weights use the fixed reference energy 0 (fine for |beta (E - mu N)| << 700)."""
    N = Lx * Ly
    coords = np.array([(i % Lx, i // Lx) for i in range(N)])
    qs = [(2 * np.pi / Lx, 0.0), (0.0, 2 * np.pi / Ly)]
    nb = len(betas)
    Z = np.zeros(nb)
    acc = {k: np.zeros(nb) for k in ("n", "E", "kx", "d", "bb", "sz2")}
    lam = np.zeros((nb, len(qs)))
    t0 = time.time()
    for Nu in range(N + 1):
        for Nd in range(N + 1):
            Ntot = Nu + Nd
            if Ntot == 0 or Ntot == 2 * N:
                E = np.array([U * N * 0.25]); kx = np.zeros(1)
                d = np.array([float(N) if Nu else 0.0]); bb = np.array([0.0]); Mq = None
            else:
                hi, H, Kx, Dm, BB, jl = build_sector(Lx, Ly, Nu, Nd, U, t)
                E, V = np.linalg.eigh(H)
                diag = lambda M: np.real(np.einsum("ij,ik,kj->j", V.conj(), M, V))
                kx, d, bb = diag(Kx), diag(Dm), diag(BB)
                Mq = []
                for (qx, qy) in qs:
                    jq = sum(np.exp(-1j * (qx * coords[i, 0] + qy * coords[i, 1])) * o for i, o in jl)
                    Mq.append(np.abs(V.conj().T @ jq @ V) ** 2)
                del H, V
            for ib, beta in enumerate(betas):
                Eg = E - mu * Ntot
                w = np.exp(-beta * Eg)
                Z[ib] += w.sum()
                acc["n"][ib] += Ntot * w.sum()
                acc["E"][ib] += (E * w).sum()
                acc["kx"][ib] += (kx * w).sum()
                acc["d"][ib] += (d * w).sum()
                acc["bb"][ib] += (bb * w).sum()
                acc["sz2"][ib] += (Nu - Nd) ** 2 * w.sum()
                if Mq is not None:
                    # Lehmann: sum_mn |<m|j|n>|^2 (w_n - w_m)/(E_m - E_n); equal-energy limit beta w_m
                    dE = Eg[:, None] - Eg[None, :]
                    wm, wn = w[:, None], w[None, :]
                    with np.errstate(divide="ignore", invalid="ignore"):
                        K = np.where(np.abs(dE) > 1e-9, (wn - wm) / dE, beta * wm)
                    for iq, M in enumerate(Mq):
                        lam[ib, iq] += (M * K).sum()
        print(f"  Nu={Nu} done, {time.time() - t0:.0f} s", flush=True)

    out = []
    for ib, beta in enumerate(betas):
        n = acc["n"][ib] / Z[ib] / N
        BBv = acc["bb"][ib] / Z[ib]
        # <DD+> = <D+D> + N - n N   (b_i b+_j = b+_j b_i + delta_ij (1 - n_iu - n_id))
        Ps = (2 * BBv + N - n * N) / N
        LamL, LamT = lam[ib] / Z[ib] / N
        r = dict(Lx=Lx, Ly=Ly, U=U, mu=mu, beta=beta, n=n, E=acc["E"][ib] / Z[ib] / N,
                 kin_x=acc["kx"][ib] / Z[ib] / N, docc=acc["d"][ib] / Z[ib] / N, Ps=Ps,
                 chi_s=beta * acc["sz2"][ib] / Z[ib] / N / 4, LamL=LamL, LamT=LamT)
        r["rho_s"] = (LamL - LamT) / 4
        out.append(r)
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--Lx", type=int, default=4)
    p.add_argument("--Ly", type=int, default=2)
    p.add_argument("--U", type=float, default=-4.0)
    p.add_argument("--mu", type=float, default=-0.5)
    p.add_argument("--betas", type=str, default="2,4")
    p.add_argument("--out", type=str, default="")
    a = p.parse_args()
    res = run(a.Lx, a.Ly, a.U, a.mu, [float(b) for b in a.betas.split(",")])
    for r in res:
        print(json.dumps(r))
    if a.out:
        with open(a.out, "a") as f:
            for r in res:
                f.write(json.dumps(r) + "\n")
