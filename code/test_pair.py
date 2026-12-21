"""Exact Fock-space check of the Wick pair estimator (vafqmc.make_funcs(...).pair) for single field pairs.
State ordering: |S_up> x |S_dn> = c+_{u1}..c+_{un} c+_{d1}..c+_{dm} |0> (all up operators left of the down operators)."""
import sys, os
import numpy as np, jax, jax.numpy as jnp
jax.config.update("jax_enable_x64", True)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import vafqmc as v
from test_h2 import basis, slater, random_params


def annih(N, n, k):
    """c_k from the n- to the (n-1)-particle sector of one spin (sector-internal Jordan-Wigner sign)."""
    B = basis(N, n); B1 = {s: i for i, s in enumerate(basis(N, n - 1))}
    C = np.zeros((len(B1), len(B)))
    for col, s in enumerate(B):
        if k in s:
            p = s.index(k); C[B1[tuple(x for x in s if x != k)], col] = (-1) ** p
    return C


def vec(p, x, Bu, Bd):
    (Ru, lu, pu), (Rd, ld, pd) = v.propagate(p, x)
    return (slater(np.asarray(Ru), Bu) * np.exp(lu) * pu)[:, None] * (slater(np.asarray(Rd), Bd) * np.exp(ld) * pd)[None, :]


def b_apply(Psi, k, l, N, nu, nd):
    """b_kl |Psi> = (c_ld c_ku - c_lu c_kd)/sqrt2 |Psi>, Psi as (dim_up, dim_dn) matrix; c of a down electron passes the
    remaining up operators: sign (-1)^(number of up electrons at that moment)."""
    t1 = (-1) ** (nu - 1) * annih(N, nu, k) @ Psi @ annih(N, nd, l).T          # c_ld c_ku
    t2 = (-1) ** nu * annih(N, nu, l) @ Psi @ annih(N, nd, k).T                # c_lu c_kd: c_kd first (passes nu ups), then c_lu
    return (t1 - t2) / np.sqrt(2)


def check(Lx, Ly, nu, nd, L, apbcx=False, apbcy=False, disps=((2, 0), (0, 2), (1, 1), (0, 0))):
    N = Lx * Ly
    h = v.hopping(Lx, Ly, -0.2, 0.1, apbcx=apbcx, apbcy=apbcy)
    p = random_params(h, nu, nd, 8.0, L, 0.4, 1)
    el, _, _ = v.make_funcs(h, 8.0)
    spec = v.pair_spec(Lx, Ly, disps, apbcx, apbcy); I, J, W, Mi = (np.asarray(t) for t in spec)
    Bu, Bd = basis(N, nu), basis(N, nd)
    rng = np.random.default_rng(3); worst = 0.0
    for _ in range(3):
        xx = jnp.asarray(rng.choice([-1.0, 1.0], size=(2, L, N)))
        pd, sg, lw = el.pair(p, xx, spec)
        R = vec(p, xx[1], Bu, Bd); Lv = vec(p, xx[0], Bu, Bd); o = np.sum(np.conj(Lv) * R)
        def D(i, Psi):   # D_i |Psi> = 1/2 sum_delta conj(w) b_{i,i+delta} |Psi>
            return sum(0.5 * W[a, i] * b_apply(Psi, i, J[a, i], N, nu, nd) for a in range(4))
        ex = []
        for r in range(len(disps)):
            s = sum(np.sum(np.conj(D(i, Lv)) * D(Mi[r, i], R)) for i in range(N)) / N / o
            ex.append(s)
        worst = max(worst, np.max(np.abs(np.asarray(pd) - np.array(ex))) / np.max(np.abs(ex)))
    print(f"{Lx}x{Ly} {nu}+{nd} apbc {apbcx},{apbcy}: max rel. dev. P_d Wick vs Fock = {worst:.2e}   (P_d sample {np.round(np.real(ex), 5)})")


if __name__ == "__main__":
    check(4, 2, 2, 2, 2)
    check(4, 3, 3, 2, 2, apbcx=True)
    check(3, 4, 2, 3, 2, apbcx=True, apbcy=True, disps=((1, 2), (0, 2), (2, 1)))
