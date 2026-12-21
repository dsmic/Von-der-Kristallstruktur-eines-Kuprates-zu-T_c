"""Exact Var of a Sorella-ansatz state (vafqmc_mf builder) on 4x2 2+2 by full field sum; writes h2test.pkl for an MC check
with vafqmc_par.py --init h2test.pkl --iters 0 --h2 (same Lx Ly N U --mf --tau --seed)."""
import itertools, sys, os, pickle
import numpy as np, jax, jax.numpy as jnp
jax.config.update("jax_enable_x64", True)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import vafqmc as v
from vafqmc_mf import make_builder
from test_h2 import fock_H, slater
Lx, Ly, nu, nd, U, n, tau, seed = 4, 2, 2, 2, 8.0, 2, 0.5, 5
theta, build = make_builder(Lx, Ly, nu, nd, U, n, tau, -0.19, 0.18, True, 0.0, af0=0.3, af=0.1, seed=seed)
rng = np.random.default_rng(0)
theta = jax.tree_util.tree_map(lambda t: jnp.asarray(np.asarray(t) + 0.1 * rng.standard_normal(np.shape(t))), theta)
pickle.dump(jax.tree_util.tree_map(np.asarray, theta), open("h2test.pkl", "wb"))
p = build(theta); N = Lx * Ly
h = v.hopping(Lx, Ly, -0.19, 0.18, apbcx=True); H, Bu, Bd = fock_H(h, U, N, nu, nd)
idx_u = jnp.array(Bu); idx_d = jnp.array(Bd)
def vec(x):
    (Ru, lu, pu), (Rd, ld, pd) = v.propagate(p, x)
    su = jnp.linalg.det(Ru[idx_u, :]) * jnp.exp(lu); sd = jnp.linalg.det(Rd[idx_d, :]) * jnp.exp(ld)
    return jnp.kron(su, sd)
xs = jnp.array(list(itertools.product([-1.0, 1.0], repeat=n * N))).reshape(-1, n, N)
psi = np.asarray(jax.jit(lambda X: jnp.sum(jax.lax.map(lambda c: jax.vmap(vec)(c).sum(0), X.reshape(64, -1, n, N)), 0))(xs))
nrm = np.vdot(psi, psi).real; E = np.vdot(psi, H @ psi).real / nrm; H2 = np.vdot(psi, H @ (H @ psi)).real / nrm
E0 = np.linalg.eigvalsh(H)[0]
print(f"exact: E = {E:.6f}, Var = {H2 - E**2:.6f}  (ED ground state {E0:.6f}; {len(xs)} field configs per side)")
