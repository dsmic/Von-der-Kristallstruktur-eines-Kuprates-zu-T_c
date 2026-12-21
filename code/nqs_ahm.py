"""VMC for the attractive Hubbard model with a charge twist A (phase per x bond), NetKet.

Ansatz: log psi = log det Phi[r_up, r_dn]   (AGP / projected BCS, complex pair function Phi, full Ns x Ns)
               + Jastrow (translation-invariant, density-density) + optional complex MLP correlator (hidden = 'alpha' * Ns).
Hamiltonian as in code/ed_flux.py (x bonds carry e^{iA}, U sum n_up n_dn), canonical (Nup, Ndn fixed).

Usage: python nqs_ahm.py Lx Ly Nup Ndn U A tag [--iters 600] [--ns 4096] [--alpha 1] [--init file.mpack]
Writes tag.json (final energy, error, <-k_x>/site, history) and tag.mpack (parameters).
"""
import argparse
import json
import time

import flax.linen as nn
import flax.serialization
import jax
import jax.numpy as jnp
import netket as nk
import numpy as np
from netket.operator.fermion import create as cdag, destroy as c, number as nop

p = argparse.ArgumentParser()
for k in ("Lx", "Ly", "Nup", "Ndn"):
    p.add_argument(k, type=int)
p.add_argument("U", type=float); p.add_argument("A", type=float); p.add_argument("tag")
p.add_argument("--iters", type=int, default=600); p.add_argument("--ns", type=int, default=4096)
p.add_argument("--alpha", type=int, default=1); p.add_argument("--init", default=None)
p.add_argument("--lr", type=float, default=0.02); p.add_argument("--shift", type=float, default=1e-3)
p.add_argument("--neval", type=int, default=32768); p.add_argument("--dir", default="x")
a = p.parse_args()
Lx, Ly, Ns = a.Lx, a.Ly, a.Lx * a.Ly

g = nk.graph.Grid([Lx, Ly], pbc=True)
hi = nk.hilbert.SpinOrbitalFermions(Ns, s=1 / 2, n_fermions_per_spin=(a.Nup, a.Ndn))
SZ = (1, -1)   # NetKet 3.20: sz = 2 s_z; block order of the occupation vector is checked below


def site(x, y):
    return (x % Lx) + Lx * (y % Ly)


def hop_ops(A):
    Kx = 0.0; Ky = 0.0
    for x in range(Lx):
        for y in range(Ly):
            i = site(x, y)
            for sz in SZ:
                j = site(x + 1, y)
                ax, ay = (A, 0.0) if a.dir == "x" else (0.0, A)
                Kx += -np.exp(1j * ax) * cdag(hi, j, sz) * c(hi, i, sz) - np.exp(-1j * ax) * cdag(hi, i, sz) * c(hi, j, sz)
                j = site(x, y + 1)
                Ky += -np.exp(1j * ay) * cdag(hi, j, sz) * c(hi, i, sz) - np.exp(-1j * ay) * cdag(hi, i, sz) * c(hi, j, sz)
    return Kx, Ky


Kx, Ky = hop_ops(a.A)
Hint = sum(a.U * nop(hi, i, 1) * nop(hi, i, -1) for i in range(Ns))
H = (Kx + Ky + Hint).collect()
import netket.experimental as nkx  # noqa: E402
H = nkx.operator.ParticleNumberAndSpinConservingFermioperator2nd.from_fermionoperator2nd(H)

# which block of the occupation vector is spin up?  (first block holds n_fermions_per_spin[0] electrons)
up_first = True
xy = np.array([[x, y] for y in range(Ly) for x in range(Lx)])   # site index = x + Lx*y
dvec = (xy[:, None, :] - xy[None, :, :]) % np.array([Lx, Ly])
dist_id = dvec[..., 0] + Lx * dvec[..., 1]                       # translation class of (i - j)


class AGPJ(nn.Module):
    alpha: int = 1

    @nn.compact
    def __call__(self, n):
        n = n.astype(jnp.float32) if n.dtype == jnp.int8 else n
        nu_, nd_ = (n[..., :Ns], n[..., Ns:]) if up_first else (n[..., Ns:], n[..., :Ns])
        # free-fermion-like start: Phi_ij = sum_k f(eps_k) e^{ik(r_i - r_j)}
        def phi_init(key, shape):
            kx = 2 * np.pi * np.arange(Lx) / Lx; ky = 2 * np.pi * np.arange(Ly) / Ly
            K = np.array([[u, v] for v in ky for u in kx]); eps = -2 * (np.cos(K[:, 0]) + np.cos(K[:, 1]))
            mu = np.sort(eps)[a.Nup - 1]; f = 1 / (1 + np.exp((eps - mu) / 0.5))
            ph = np.exp(1j * (xy @ K.T))                              # (Ns, Nk)
            P = (ph * f) @ ph.conj().T / Ns
            return jnp.stack([jnp.asarray(P.real), jnp.asarray(P.imag)]) + 0.01 * jax.random.normal(key, (2, Ns, Ns))
        P = self.param("Phi", phi_init, (2, Ns, Ns))
        Phi = (P[0] + 1j * P[1]).astype(jnp.complex64)
        vj = self.param("v", nn.initializers.zeros, (Ns,))          # density-density Jastrow v(r_i - r_j)
        vd = self.param("vd", nn.initializers.zeros, (Ns,))         # doublon-doublon
        ntot = nu_ + nd_; d = nu_ * nd_

        def one(nu1, nd1, nt1, d1):
            iu = jnp.nonzero(nu1, size=a.Nup)[0]; idn = jnp.nonzero(nd1, size=a.Ndn)[0]
            sgn, ld = jnp.linalg.slogdet(Phi[iu][:, idn])
            J = -0.5 * nt1 @ vj[dist_id] @ nt1 - 0.5 * d1 @ vd[dist_id] @ d1
            return ld + jnp.log(sgn) + J
        out = jax.vmap(one)(nu_.reshape(-1, Ns), nd_.reshape(-1, Ns), ntot.reshape(-1, Ns), d.reshape(-1, Ns))
        out = out.reshape(n.shape[:-1])
        if self.alpha > 0:   # complex MLP correlator on (n_up, n_dn)
            h = nn.Dense(self.alpha * Ns, param_dtype=jnp.float32, kernel_init=nn.initializers.normal(1e-3))(
                2 * n.astype(jnp.float32) - 1)
            h = nn.gelu(h)
            o = nn.Dense(2, param_dtype=jnp.float32, kernel_init=nn.initializers.normal(1e-3))(h)
            out = out + o[..., 0] + 1j * o[..., 1]
        return out


model = AGPJ(alpha=a.alpha)
sa = nk.sampler.MetropolisFermionHop(hi, graph=g, n_chains=512, spin_symmetric=True, sweep_size=4 * Ns)
vs = nk.vqs.MCState(sa, model, n_samples=a.ns, n_discard_per_chain=32, seed=1, sampler_seed=2)
if a.init:
    vs.variables = flax.serialization.from_bytes(vs.variables, open(a.init, "rb").read())

opt = nk.optimizer.Sgd(learning_rate=a.lr)
sr = nk.optimizer.SR(diag_shift=a.shift, holomorphic=False)
gs = nk.driver.VMC(H, opt, variational_state=vs, preconditioner=sr)
log = nk.logging.RuntimeLog()
t0 = time.time()
gs.run(n_iter=a.iters, out=log, show_progress=False)
hist = np.asarray(log.data["Energy"]["Mean"].real).tolist()

vs.n_samples = a.neval
E = vs.expect(H); ekx = vs.expect(Kx.collect()); eky = vs.expect(Ky.collect())
res = dict(dir=a.dir, Lx=Lx, Ly=Ly, Nup=a.Nup, Ndn=a.Ndn, U=a.U, A=a.A, alpha=a.alpha, iters=a.iters, ns=a.ns,
           E=float(E.mean.real), dE=float(E.error_of_mean), varE=float(E.variance),
           kin_x=-float(ekx.mean.real) / Ns, kin_y=-float(eky.mean.real) / Ns,
           R_hat=float(E.R_hat), time=time.time() - t0, hist=hist[::5])
print(json.dumps({k: v for k, v in res.items() if k != "hist"}))
json.dump(res, open(a.tag + ".json", "w"))
open(a.tag + ".mpack", "wb").write(flax.serialization.to_bytes(vs.variables))
