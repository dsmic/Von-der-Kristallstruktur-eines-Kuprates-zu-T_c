"""Exact check of the Wick estimator <L|H^2|R>/<L|R> (vafqmc.make_funcs(...).h2) in Fock space.
(1) per field pair on 2x4 / 3x2 clusters (real and twisted, random parameters): E_L and H2_L against explicit many-body vectors;
(2) full sum over all Ising fields on 2x2, L=1: Var = <H^2> - <H>^2 of psi = sum_x U(x) phi against the ratio of field sums."""
import itertools, sys, os
import numpy as np, jax, jax.numpy as jnp
jax.config.update("jax_enable_x64", True)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import vafqmc as v


def basis(N, n):
    return [s for s in itertools.combinations(range(N), n)]


def onebody(h, N, n):
    """matrix of sum_ij h_ij c+_i c_j in the n-particle space, states c+_{s1}..c+_{sn}|0>, s1<..<sn."""
    B = basis(N, n); idx = {s: k for k, s in enumerate(B)}
    K = np.zeros((len(B), len(B)), complex)
    for k, s in enumerate(B):
        occ = set(s)
        for i in range(N):
            for j in range(N):
                if h[i, j] == 0 or j not in occ or (i in occ and i != j): continue
                if i == j: K[k, k] += h[i, i]; continue
                l = list(s); p = l.index(j); sg = (-1) ** p; l.pop(p)      # c_j
                q = sum(1 for t in l if t < i); sg *= (-1) ** q; l.insert(q, i)  # c+_i
                K[idx[tuple(l)], k] += h[i, j] * sg
    return K, B


def slater(R, B):
    return np.array([np.linalg.det(R[list(s), :]) for s in B])


def fock_H(h, U, N, nu, nd):
    Ku, Bu = onebody(h, N, nu); Kd, Bd = onebody(h, N, nd)
    nu_ = np.array([[1.0 if i in s else 0.0 for i in range(N)] for s in Bu]); nd_ = np.array([[1.0 if i in s else 0.0 for i in range(N)] for s in Bd])
    H = np.kron(Ku, np.eye(len(Bd))) + np.kron(np.eye(len(Bu)), Kd) + U * np.diag((nu_ @ nd_.T).reshape(-1))
    return H, Bu, Bd


def mbvec(params, x, Bu, Bd):
    (Ru, lu, pu), (Rd, ld, pd) = v.propagate(params, x)
    return np.kron(slater(np.asarray(Ru), Bu) * np.exp(lu) * pu, slater(np.asarray(Rd), Bd) * np.exp(ld) * pd)


def random_params(h, nu, nd, U, L, tau, seed):
    p = v.init_params(h, nu, nd, U, L, tau, af=0.3, seed=seed, noise=0.2)
    rng = np.random.default_rng(seed)
    return jax.tree_util.tree_map(lambda t: jnp.asarray(np.asarray(t) + 0.05 * rng.standard_normal(np.shape(t))), p)


def check_pairs(Lx, Ly, nu, nd, U, L, A, tp=0.0, apbcx=False, npair=5):
    h = v.hopping(Lx, Ly, tp, 0.0, apbcx=apbcx, A=A); N = Lx * Ly
    H, Bu, Bd = fock_H(h, U, N, nu, nd)
    p = random_params(h, nu, nd, U, L, 0.4, 1)
    el, _, _ = v.make_funcs(h, U)
    rng = np.random.default_rng(2); worst = 0.0
    for _ in range(npair):
        xx = jnp.asarray(rng.choice([-1.0, 1.0], size=(2, L, N)))
        e, h2, sg, lw = el.h2(p, xx)
        R = mbvec(p, xx[1], Bu, Bd); Lv = mbvec(p, xx[0], Bu, Bd)
        o = np.vdot(Lv, R); ee = np.vdot(Lv, H @ R) / o; hh = np.vdot(Lv, H @ (H @ R)) / o
        worst = max(worst, abs(e - ee) / abs(ee), abs(h2 - hh) / abs(hh))
    print(f"{Lx}x{Ly} {nu}+{nd} A={A} tp={tp} apbcx={apbcx}: max rel. dev. of E_L, H2_L over {npair} pairs = {worst:.2e}")


def check_full(U=4.0, L=1):
    Lx, Ly, nu, nd = 2, 2, 1, 1; N = 4
    h = v.hopping(Lx, Ly); H, Bu, Bd = fock_H(h, U, N, nu, nd)
    p = random_params(h, nu, nd, U, L, 0.5, 3)
    el, _, _ = v.make_funcs(h, U)
    xs = [jnp.asarray(np.array(c, float).reshape(L, N)) for c in itertools.product([-1, 1], repeat=L * N)]
    psi = sum(mbvec(p, x, Bu, Bd) for x in xs)
    nrm = np.vdot(psi, psi).real; E = np.vdot(psi, H @ psi).real / nrm; H2 = np.vdot(psi, H @ (H @ psi)).real / nrm
    S = Es = H2s = 0.0
    for xl in xs:
        for xr in xs:
            e, h2, sg, lw = el.h2(p, jnp.stack([xl, xr]))
            w = sg * np.exp(lw); S += w; Es += w * e; H2s += w * h2
    print(f"2x2 1+1 U={U} L={L} full field sum: E {E:.10f} vs {float(np.real(Es / S)):.10f};  Var {H2 - E**2:.10f} vs {float(np.real(H2s / S - (Es / S) ** 2)):.10f}")


if __name__ == "__main__":
    check_pairs(2, 4, 2, 2, 8.0, 2, 0.0)
    check_pairs(3, 2, 2, 1, 8.0, 3, 0.3, tp=-0.2)
    check_pairs(4, 2, 2, 2, 6.0, 2, 0.0, tp=-0.19, apbcx=True)
    check_full()
