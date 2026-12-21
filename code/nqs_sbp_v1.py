"""VMC with a symmetric backflow-pairing (SBP) transformer ansatz, after Rende, Viteritti, Georges, arXiv:2608.12465
(re-implemented from the paper text; details not given there are our choices, marked 'ours').

psi(n) = det[ f(n)[occupied up rows, occupied down cols] ]
f_ij(n) = f0(i-j) + exp(-lam |i-j|) sum_a W_{i-j,a} y^up_{i a}(n) y^dn_{j a}(n)
  y: transformer over 2N tokens (one per site and spin), translation-equivariant ("factored" attention: weights depend
     only on (i-j, s, s'), no absolute positions). W complex (ours, needed for the flux twist), f0 static complex
     translation-invariant pairing (ours; replaces the paper's d-wave seed Delta_d, starts from a free-fermion pair function).
Hamiltonian: t = 1 (nn), t' (nnn, --tp), U; twist A per unit length along --dir on every bond (phase A * bond component).
Optimizer: VMC_SR (MinSR / NTK form since P > M), optional momentum (SPRING-like).

Usage: python nqs_sbp.py Lx Ly Nup Ndn U A tag [--tp 0] [--d 32 --layers 4 --heads 4] [--iters ..] [--init x.mpack]
"""
import argparse
import json
import time

import flax.linen as nn
import flax.serialization
import jax
import jax.numpy as jnp
import netket as nk
import netket.experimental as nkx
import numpy as np
from netket.operator.fermion import create as cdag, destroy as c, number as nop

import nk_patch  # noqa: F401  (chunked evaluation fix for NetKet 3.20.3 + JAX 0.8.0)

p = argparse.ArgumentParser()
for k in ("Lx", "Ly", "Nup", "Ndn"):
    p.add_argument(k, type=int)
p.add_argument("U", type=float); p.add_argument("A", type=float); p.add_argument("tag")
p.add_argument("--tp", type=float, default=0.0); p.add_argument("--dir", default="x")
p.add_argument("--d", type=int, default=32); p.add_argument("--layers", type=int, default=4)
p.add_argument("--heads", type=int, default=4)
p.add_argument("--iters", type=int, default=1000); p.add_argument("--ns", type=int, default=4096)
p.add_argument("--lr", type=float, default=0.02); p.add_argument("--shift", type=float, default=1e-3)
p.add_argument("--momentum", type=float, default=0.0)
p.add_argument("--neval", type=int, default=65536); p.add_argument("--chunk", type=int, default=1024)
p.add_argument("--init", default=None)
p.add_argument("--chains", type=int, default=2048); p.add_argument("--discard", type=int, default=1)
p.add_argument("--sweep", type=int, default=0); p.add_argument("--profile", action="store_true"); p.add_argument("--every", type=int, default=50)
p.add_argument("--chunkbwd", type=int, default=0)
p.add_argument("--cy", action="store_true", help="complex backflow output y = y_re + i y_im (ours)")
a = p.parse_args()
Lx, Ly, Ns = a.Lx, a.Ly, a.Lx * a.Ly

g = nk.graph.Grid([Lx, Ly], pbc=True)
hi = nk.hilbert.SpinOrbitalFermions(Ns, s=1 / 2, n_fermions_per_spin=(a.Nup, a.Ndn))


def site(x, y):
    return (x % Lx) + Lx * (y % Ly)


def hop(bonds, A):
    """sum over sites and given bond vectors (dx, dy, t) of -t e^{i A b} c+_{r+b} c_r + h.c., b = bond component on dir"""
    K = 0.0
    for x in range(Lx):
        for y in range(Ly):
            i = site(x, y)
            for dx, dy, t in bonds:
                j = site(x + dx, y + dy); ph = np.exp(1j * A * (dx if a.dir == "x" else dy))
                for sz in (1, -1):
                    K += -t * ph * cdag(hi, j, sz) * c(hi, i, sz) - t * np.conj(ph) * cdag(hi, i, sz) * c(hi, j, sz)
    return K


Kx, Ky = hop([(1, 0, 1.0)], a.A), hop([(0, 1, 1.0)], a.A)
H = Kx + Ky + sum(a.U * nop(hi, i, 1) * nop(hi, i, -1) for i in range(Ns))
if a.tp != 0:
    H = H + hop([(1, 1, a.tp), (1, -1, a.tp)], a.A)
H = nkx.operator.ParticleNumberAndSpinConservingFermioperator2nd.from_fermionoperator2nd(H.collect())

xy = np.array([[x, y] for y in range(Ly) for x in range(Lx)])
dv = (xy[:, None, :] - xy[None, :, :]) % np.array([Lx, Ly])
DID = dv[..., 0] + Lx * dv[..., 1]                                     # translation class of i - j
dmin = np.minimum(dv, np.array([Lx, Ly]) - dv)
DIST = np.sqrt((dmin ** 2).sum(-1)).astype(np.float32)                 # torus distance |i - j|


def f0_init(key, shape):   # free-fermion-like pair function f0(r) = sum_k g(eps_k) e^{ikr}
    kx = 2 * np.pi * np.arange(Lx) / Lx; ky = 2 * np.pi * np.arange(Ly) / Ly
    K = np.array([[u, v] for v in ky for u in kx])
    eps = -2 * (np.cos(K[:, 0]) + np.cos(K[:, 1])) - 4 * a.tp * np.cos(K[:, 0]) * np.cos(K[:, 1])
    mu = np.sort(eps)[a.Nup - 1]; gk = 1 / (1 + np.exp((eps - mu) / 0.5))
    f = (np.exp(1j * xy @ K.T) * gk).sum(1) / Ns                        # f0 at displacement r = xy
    return (jnp.stack([jnp.asarray(f.real), jnp.asarray(f.imag)]).astype(jnp.float32) \
        + 1e-3 * jax.random.normal(key, shape, jnp.float32)).astype(jnp.float64)


class Layer(nn.Module):
    d: int
    heads: int

    @nn.compact
    def __call__(self, x):                       # x: (B, 2N, d)
        dh = self.d // self.heads
        h = nn.LayerNorm(param_dtype=jnp.float64, dtype=jnp.float32)(x)
        v = nn.Dense(self.d, use_bias=False, param_dtype=jnp.float64, dtype=jnp.float32)(h).reshape(*h.shape[:-1], self.heads, dh)
        aw = self.param("attn", nn.initializers.normal(1.0 / Ns), (self.heads, 2, 2, Ns), jnp.float64).astype(jnp.float32)
        Afull = aw[:, :, :, DID]                                      # (H, s, s', N, N)
        Afull = Afull.transpose(0, 1, 3, 2, 4).reshape(self.heads, 2 * Ns, 2 * Ns)
        o = jnp.einsum("hst,bthc->bshc", Afull, v).reshape(*h.shape)
        x = x + nn.Dense(self.d, param_dtype=jnp.float64, dtype=jnp.float32)(o)
        h = nn.LayerNorm(param_dtype=jnp.float64, dtype=jnp.float32)(x)
        h = nn.Dense(2 * self.d, param_dtype=jnp.float64, dtype=jnp.float32)(h)
        return x + nn.Dense(self.d, param_dtype=jnp.float64, dtype=jnp.float32)(nn.gelu(h))


class SBP(nn.Module):
    d: int
    layers: int
    heads: int

    @nn.compact
    def __call__(self, n):
        shp = n.shape[:-1]
        n = n.reshape(-1, 2 * Ns)
        tok = jnp.concatenate([jnp.zeros(Ns, jnp.int32), jnp.ones(Ns, jnp.int32)])   # spin block of each token
        emb = self.param("emb", nn.initializers.normal(1.0), (2, 2, self.d), jnp.float64).astype(jnp.float32)           # [spin block, occupation]
        x = emb[tok[None, :], n.astype(jnp.int32)]                                    # (B, 2N, d)
        for _ in range(self.layers):
            x = Layer(self.d, self.heads)(x)
        y = nn.LayerNorm(param_dtype=jnp.float64, dtype=jnp.float32)(x)
        if a.cy:   # imaginary part of the backflow features, starts at zero
            y = y + 1j * nn.Dense(self.d, param_dtype=jnp.float64, dtype=jnp.float32, name="y_im",
                                  kernel_init=nn.initializers.zeros)(y)
        yu, yd = y[:, :Ns], y[:, Ns:]
        W = self.param("W", nn.initializers.normal(1e-2 / np.sqrt(self.d)), (2, Ns, self.d), jnp.float64).astype(jnp.float32)
        Wc = (W[0] + 1j * W[1])[DID]                                    # (N, N, d) by displacement i-j
        lam = self.param("lam", nn.initializers.constant(0.5), (), jnp.float64).astype(jnp.float32)
        F0 = self.param("f0", f0_init, (2, Ns)).astype(jnp.float32)
        f0 = (F0[0] + 1j * F0[1])[DID]
        f = f0[None] + jnp.exp(-jnp.abs(lam) * DIST)[None] * jnp.einsum("ija,bia,bja->bij", Wc, yu, yd)

        def one(fb, nb):
            iu = jnp.nonzero(nb[:Ns], size=a.Nup)[0]; idn = jnp.nonzero(nb[Ns:], size=a.Ndn)[0]
            s, ld = jnp.linalg.slogdet(fb[iu][:, idn])
            return ld + jnp.log(s)
        return jax.vmap(one)(f.astype(jnp.complex64), n).reshape(shp)


model = SBP(a.d, a.layers, a.heads)
sa = nk.sampler.MetropolisFermionHop(hi, graph=g, n_chains=a.chains, spin_symmetric=True,
                                   sweep_size=a.sweep or Ns)
vs = nk.vqs.MCState(sa, model, n_samples=a.ns, n_discard_per_chain=a.discard, seed=1, sampler_seed=2, chunk_size=a.chunk)
if a.init:
    old = flax.serialization.msgpack_restore(open(a.init, "rb").read())
    new = flax.serialization.to_state_dict(vs.variables)

    def merge(n_, o_):   # copy matching entries; new submodules (e.g. y_im) keep their init
        return {k: (merge(v, o_[k]) if isinstance(v, dict) else o_[k]) if k in o_ else v for k, v in n_.items()}
    vs.variables = flax.serialization.from_state_dict(vs.variables, merge(new, old))
vs.sample(n_discard_per_chain=64)   # burn-in once; chains persist between iterations
print("parameters:", vs.n_parameters, flush=True)

gs = nk.driver.VMC_SR(H, nk.optimizer.Sgd(learning_rate=a.lr), diag_shift=a.shift, variational_state=vs,
                      use_ntk=True, momentum=a.momentum if a.momentum > 0 else None,
                      chunk_size_bwd=a.chunkbwd or None)
log = nk.logging.RuntimeLog()
if a.profile:   # time the pieces of one iteration, then exit
    def tm(lab, f, k=3):
        f(); t = time.time()
        for _ in range(k):
            r = f()
        jax.block_until_ready(jax.tree_util.tree_leaves(r)) if r is not None else None
        print(f"{lab}: {(time.time() - t) / k:.2f}s", flush=True)
    tm("sample", lambda: vs.sample())
    tm("logpsi 1 batch", lambda: vs.log_value(vs.samples.reshape(-1, 2 * Ns)))
    tm("expect H", lambda: vs.expect(H).mean)
    tm("full step", lambda: gs.run(n_iter=1, out=None, show_progress=False))
    raise SystemExit
t0 = time.time()
for blk in range(0, a.iters, a.every):   # progress every a.every steps
    gs.run(n_iter=min(a.every, a.iters - blk), out=log, show_progress=False)
    e = np.asarray(log.data["Energy"]["Mean"].real)
    print(f"it {blk + a.every}: E={e[-a.every:].mean():.5f} min={np.nanmin(e[-a.every:]):.5f} "
          f"nan={int(np.isnan(e).sum())} ({time.time() - t0:.0f}s)", flush=True)
hist = np.asarray(log.data["Energy"]["Mean"].real).tolist()

vs.n_samples = a.neval
E = vs.expect(H); ekx = vs.expect(Kx.collect()); eky = vs.expect(Ky.collect())
res = dict(model="sbp", d=a.d, layers=a.layers, heads=a.heads, P=int(vs.n_parameters), dir=a.dir, tp=a.tp,
           Lx=Lx, Ly=Ly, Nup=a.Nup, Ndn=a.Ndn, U=a.U, A=a.A, iters=a.iters, ns=a.ns,
           E=float(E.mean.real), dE=float(E.error_of_mean), varE=float(E.variance),
           kin_x=-float(ekx.mean.real) / Ns, kin_y=-float(eky.mean.real) / Ns,
           R_hat=float(E.R_hat), time=time.time() - t0, hist=hist[::5])
print(json.dumps({k: v for k, v in res.items() if k != "hist"}))
json.dump(res, open(a.tag + ".json", "w"))
open(a.tag + ".mpack", "wb").write(flax.serialization.to_bytes(vs.variables))
