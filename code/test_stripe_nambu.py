"""Canonical stripe ansatz (vafqmc_mf, --stripe) vs the same state in the Nambu builder (Delta = 0, mu0 in the gap of both spin
spectra): local energies per Ising configuration must agree. usage: python test_stripe_nambu.py"""
import sys, os, numpy as np, jax, jax.numpy as jnp
jax.config.update("jax_enable_x64", True)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import vafqmc_nambu as vn
from vafqmc_mf import make_builder
from vafqmc import hopping, make_funcs
Lx, Ly, Nsp, U, tp, P, n = 8, 4, 14, 4.0, -0.2, 8, 2
rng = np.random.default_rng(3)
thc, bc = make_builder(Lx, Ly, Nsp, Nsp, U, n, 0.5, tp, 0.0, False, 0.0, af=0.1, stripe=P, stripe_dir="x", m0=0.4, v0=0.2, phibreak=0.0)
thc = {k: jnp.asarray(np.asarray(v) + 0.03 * rng.standard_normal(np.shape(v))) for k, v in thc.items()}
pc = bc(thc)
h = hopping(Lx, Ly, tp, 0.0)
eloc_c = make_funcs(jnp.asarray(h), U, 0.0, None)[0]
# Nambu: same alpha (t, t', t''), D_AF 0, mu, Delta 0; alpha0 (t'0, t''0, 0, mu0, 0); stripe leaves copied
a, a0 = np.asarray(thc["alpha"]), np.asarray(thc["alpha0"])
thn, bn = vn.nambu_builder(Lx, Ly, 2 * Nsp, U, n, 0.5, tp, 0.0, False, 0.0, mu0=0.0, d0=0.0, af0=0.0, stripe=P, stripe_dir="x")
# mu0 in the common gap of the two spin spectra of the state Hamiltonian
Pm = np.eye(P)[np.array([i % Lx for i in range(Lx * Ly)]) % P]; stag = np.array([(-1.0) ** (i % Lx + i // Lx) for i in range(Lx * Ly)])
m_, v_ = Pm @ np.asarray(thc["sm0"]), Pm @ (np.asarray(thc["sv0"]) - np.mean(np.asarray(thc["sv0"])))
h0 = hopping(Lx, Ly, a0[0], a0[1])
eu = np.linalg.eigvalsh(h0 + np.diag(m_ * stag + v_)); ed = np.linalg.eigvalsh(h0 + np.diag(-m_ * stag + v_))
mu0 = 0.5 * (max(eu[Nsp - 1], ed[Nsp - 1]) + min(eu[Nsp], ed[Nsp])); print("gaps", eu[Nsp] - eu[Nsp - 1], ed[Nsp] - ed[Nsp - 1], "mu0", mu0)
thn = dict(thn, alpha=jnp.array([a[0], a[1], a[2], 0.0, mu0, 0.0]), alpha0=jnp.array([a0[0], a0[1], 0.0, mu0, 0.0]), w=thc["w"], c=thc["c"],
           sm=thc["sm"], sv=thc["sv"], sm0=thc["sm0"], sv0=thc["sv0"])
pn = bn(thn)
eloc_n = vn.make_funcs(jnp.asarray(h), U, 0.0, None)[0]
for k in range(4):
    x = jnp.asarray(np.where(rng.random((2, n, Lx * Ly)) < 0.5, 1.0, -1.0))
    Ec = complex(eloc_c(pc, x)[0]); En = complex(eloc_n(pn, x)[0])
    print(f"config {k}: E_L canonical {Ec.real:+.10f}{Ec.imag:+.1e}j   Nambu {En.real:+.10f}{En.imag:+.1e}j   diff {abs(Ec - En):.1e}")
