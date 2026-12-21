"""Joint VMC of ONE size-independent SBP state on several clusters (12.12.2026).

Same ansatz as nqs_sbp.py (transformer backflow + pair determinant), but the three displacement-indexed tables
(attention weights attn, backflow pair weights W, static pair function f0) are functions of the PHYSICAL displacement r on
the infinite lattice, stored on a common window |rx| <= Rx, |ry| <= Ry (Rx, Ry = largest half extent of the clusters).
Each cluster uses the image sum over all window points r that fall onto its translation class c:
    attn_c = sum_r attn(r)
    f0_c   = sum_r e^{i a0.r} f0(r)                       (a0 = boundary offset / L: uniform gauge, carries the BC sign)
    Wenv_c = sum_r e^{i a0.r} e^{-lam |r|} W(r)           (envelope per image, |r| physical)
For a periodic configuration on the infinite lattice this is the exact torus form of a translation-invariant linear
attention and of the pair function f(r_i - r_j) (the uniform-gauge phase convention is that of transfer_full.py).
All other parameters (embedding, dense layers, LayerNorm, lam, y_im) are size independent anyway.

Training: stacked minSR (NTK form) over the samples of all clusters, objective sum_i w_i E_i with
w_i = Ns_max / Ns_i (energy per site, the largest cluster has weight 1 like a single nqs_sbp.py run).
Per cluster i: rows O_i sqrt(w_i / M_i), right-hand side 2 (E_loc - E_i) sqrt(w_i / M_i)  (NetKet _prepare_input form).

Outputs: tag.mpack (window parameters), tag.json (per-cluster results), tag_<Lx>x<Ly>.mpack per cluster in the
nqs_sbp.py format (same log psi; evaluate with nqs_sbp.py --init ... --iters 0, also on clusters that were not trained).

Usage: python nqs_sbp_joint.py tag --cl Lx,Ly,Nup,Ndn,px,py [--cl ...] [--tp .. --tpp ..] [--U 8]
       px, py in units of pi (0 periodic, 1 antiperiodic)
       --init x.mpack --initgeo Lx,Ly,px,py   start from an nqs_sbp.py state (tables mapped by nearest image)
       --initjoint x.mpack                    start from a joint state (window parameters)
       --export Lx,Ly,Nup,Ndn,px,py           only write the nqs_sbp.py-format mpack of this cluster from --initjoint
"""
import argparse
import json
import os
import pickle
import time

import flax.linen as nn
import flax.serialization
import jax
import jax.numpy as jnp
import netket as nk
import netket.experimental as nkx
import numpy as np
import optax
from netket.operator.fermion import create as cdag, destroy as c, number as nop

import nk_patch  # noqa: F401

p = argparse.ArgumentParser()
p.add_argument("tag")
p.add_argument("--cl", action="append", required=True, help="Lx,Ly,Nup,Ndn,px,py (px,py in units of pi)")
p.add_argument("--wts", default="", help="comma list of weights (default Ns_max/Ns_i)")
p.add_argument("--U", type=float, default=8.0); p.add_argument("--tp", type=float, default=0.0); p.add_argument("--tpp", type=float, default=0.0)
p.add_argument("--d", type=int, default=32); p.add_argument("--layers", type=int, default=4); p.add_argument("--heads", type=int, default=4)
p.add_argument("--cy", action="store_true"); p.add_argument("--dw", type=float, default=0.0)
p.add_argument("--center", action="store_true", help="center backflow features over the occupied sites of each spin (also drops the linear terms: FAILED, c105s0 E=-2.9)")
p.add_argument("--nomean", action="store_true", help="subtract only W*ybar_up*ybar_dn (mean features over occupied sites): no constant channel -> mean pair function in f0")
p.add_argument("--iters", type=int, default=200); p.add_argument("--ns", type=int, default=2048, help="samples per cluster")
p.add_argument("--chains", type=int, default=1024); p.add_argument("--discard", type=int, default=1)
p.add_argument("--lr", type=float, default=0.02); p.add_argument("--shift", type=float, default=1e-3)
p.add_argument("--decay", type=int, default=0); p.add_argument("--decayfac", type=float, default=0.1)
p.add_argument("--every", type=int, default=25); p.add_argument("--resume", action="store_true")
p.add_argument("--chunk", type=int, default=256); p.add_argument("--chunkbwd", type=int, default=0)
p.add_argument("--neval", type=int, default=65536); p.add_argument("--evalpart", type=int, default=16384)
p.add_argument("--init", default=None); p.add_argument("--initgeo", default=None)
p.add_argument("--pad", default="zero", choices=["zero", "edge"], help="--init: window points outside the source range: zero (default, much better) or copy of the nearest in-range point (edge: 10x10->10x15 E=+42 vs -107.6 with zero)")
p.add_argument("--initjoint", default=None); p.add_argument("--export", default=None)
p.add_argument("--seed", type=int, default=1)
a = p.parse_args()

# ---------------------------------------------------------------- geometry
CL = [tuple(int(v) for v in s.split(",")) for s in a.cl]
RX = max(L[0] // 2 for L in CL); RY = max(L[1] // 2 for L in CL)
WIN = np.array([[rx, ry] for ry in range(-RY, RY + 1) for rx in range(-RX, RX + 1)])   # window displacements
NW = len(WIN); WDIST = np.sqrt((WIN ** 2).sum(1))


class Geo:
    def __init__(self, Lx, Ly, Nup, Ndn, px, py):
        self.Lx, self.Ly, self.Nup, self.Ndn, self.Ns = Lx, Ly, Nup, Ndn, Lx * Ly
        self.phx, self.phy = px * np.pi, py * np.pi
        self.a0 = np.array([self.phx / Lx, self.phy / Ly])
        self.xy = np.array([[x, y] for y in range(Ly) for x in range(Lx)])
        dv = (self.xy[:, None, :] - self.xy[None, :, :]) % np.array([Lx, Ly])
        self.DID = dv[..., 0] + Lx * dv[..., 1]
        dmin = np.minimum(dv, np.array([Lx, Ly]) - dv)
        self.DIST = np.sqrt((dmin ** 2).sum(-1))
        self.QR = (2 * self.a0[0] * self.xy[:, 0] + 2 * self.a0[1] * self.xy[:, 1]).astype(np.float32)
        cls = (WIN[:, 0] % Lx) + Lx * (WIN[:, 1] % Ly)                    # class of each window point
        self.PA = np.zeros((self.Ns, NW), np.float32); self.PA[cls, np.arange(NW)] = 1.0
        self.PC = self.PA * np.exp(1j * WIN @ self.a0)[None, :]          # with uniform-gauge phase
        # nearest-image range of this torus (for mapping a single-cluster table INTO the window)
        self.near = (np.abs(WIN[:, 0]) <= Lx / 2) & (np.abs(WIN[:, 1]) <= Ly / 2)
        self.cnt = np.bincount(cls[self.near], minlength=self.Ns)          # window images per class within range
        self.cls = cls
        self.name = f"{Lx}x{Ly}"

    def to_window(self, tab, phase):   # class table (..., Ns) of THIS torus -> window table, exact inverse of image sum
        ph = np.exp(-1j * WIN @ self.a0) if phase else np.ones(NW)
        w = np.where(self.near, ph / np.maximum(self.cnt[self.cls], 1), 0.0)
        out = tab[..., self.cls] * w
        return out if phase else out.real


G = [Geo(*L) for L in CL]
NSMAX = max(g_.Ns for g_ in G)
W8 = [float(v) for v in a.wts.split(",")] if a.wts else [NSMAX / g_.Ns for g_ in G]
assert len(W8) == len(G)
GREF = G[int(np.argmax([g_.Ns for g_ in G]))]


def hamiltonian(g_):
    hi = nk.hilbert.SpinOrbitalFermions(g_.Ns, s=1 / 2, n_fermions_per_spin=(g_.Nup, g_.Ndn))
    site = lambda x, y: (x % g_.Lx) + g_.Lx * (y % g_.Ly)
    AX, AY = g_.a0
    H = 0.0
    for dx, dy, t in [(1, 0, 1.0), (0, 1, 1.0)] + ([(1, 1, a.tp), (1, -1, a.tp)] if a.tp else []) + ([(2, 0, a.tpp), (0, 2, a.tpp)] if a.tpp else []):
        for x in range(g_.Lx):
            for y in range(g_.Ly):
                i, j = site(x, y), site(x + dx, y + dy); ph = np.exp(1j * (AX * dx + AY * dy))
                for sz in (1, -1):
                    H += -t * ph * cdag(hi, j, sz) @ c(hi, i, sz) - t * np.conj(ph) * cdag(hi, i, sz) @ c(hi, j, sz)
    H = H + sum(a.U * nop(hi, i, 1) @ nop(hi, i, -1) for i in range(g_.Ns))
    return hi, nkx.operator.ParticleNumberAndSpinConservingFermioperator2nd.from_fermionoperator2nd(H.collect())


def f0_seed_code(g_):   # nqs_sbp.py f0_init (without noise), code gauge, class table of g_
    kx = 2 * np.pi * np.arange(g_.Lx) / g_.Lx; ky = 2 * np.pi * np.arange(g_.Ly) / g_.Ly
    K = np.array([[u, v] for v in ky for u in kx])
    cx, cy = np.cos(K[:, 0] - g_.a0[0]), np.cos(K[:, 1] - g_.a0[1])
    eps = -2 * (cx + cy) - 4 * a.tp * cx * cy - 2 * a.tpp * (2 * cx ** 2 - 1 + 2 * cy ** 2 - 1)
    mu = np.sort(eps)[g_.Nup - 1]; gk = 1 / (1 + np.exp((eps - mu) / 0.5))
    if a.dw > 0:
        mu = 0.5 * (np.sort(eps)[g_.Nup - 1] + np.sort(eps)[g_.Nup]); xi = eps - mu
        dk = a.dw * (cx - cy) + 0.02
        gd = dk / (xi + np.sqrt(xi ** 2 + dk ** 2))
        gk = gd * np.abs(gk).max() / np.abs(gd).max()
    return (np.exp(1j * g_.xy @ K.T) * gk).sum(1) / g_.Ns


F0SEED = GREF.to_window(f0_seed_code(GREF), True)


# ---------------------------------------------------------------- model
def make_model(g_):
    Ns, DID = g_.Ns, g_.DID
    PA, PCr, PCi = jnp.asarray(g_.PA), jnp.asarray(g_.PC.real, jnp.float32), jnp.asarray(g_.PC.imag, jnp.float32)
    WD = jnp.asarray(WDIST, jnp.float32); QR = jnp.asarray(g_.QR)

    def csum(tr, ti):   # complex window table (tr + i ti) (..., NW) -> class table (..., Ns) with phases
        return (tr @ PCr.T - ti @ PCi.T) + 1j * (tr @ PCi.T + ti @ PCr.T)

    class Layer(nn.Module):
        d: int
        heads: int

        @nn.compact
        def __call__(self, x):
            dh = self.d // self.heads
            h = nn.LayerNorm(param_dtype=jnp.float64, dtype=jnp.float32)(x)
            v = nn.Dense(self.d, use_bias=False, param_dtype=jnp.float64, dtype=jnp.float32)(h).reshape(*h.shape[:-1], self.heads, dh)
            aw = self.param("attn", nn.initializers.normal(1.0 / NSMAX), (self.heads, 2, 2, NW), jnp.float64).astype(jnp.float32)
            Afull = (aw @ PA.T)[:, :, :, DID]
            Afull = Afull.transpose(0, 1, 3, 2, 4).reshape(self.heads, 2 * Ns, 2 * Ns)
            o = jnp.einsum("hst,bthc->bshc", Afull, v).reshape(*h.shape)
            x = x + nn.Dense(self.d, param_dtype=jnp.float64, dtype=jnp.float32)(o)
            h = nn.LayerNorm(param_dtype=jnp.float64, dtype=jnp.float32)(x)
            h = nn.Dense(2 * self.d, param_dtype=jnp.float64, dtype=jnp.float32)(h)
            return x + nn.Dense(self.d, param_dtype=jnp.float64, dtype=jnp.float32)(nn.gelu(h))

    class SBPJ(nn.Module):
        d: int
        layers: int
        heads: int

        @nn.compact
        def __call__(self, n):
            shp = n.shape[:-1]
            n = n.reshape(-1, 2 * Ns)
            tok = jnp.concatenate([jnp.zeros(Ns, jnp.int32), jnp.ones(Ns, jnp.int32)])
            emb = self.param("emb", nn.initializers.normal(1.0), (2, 2, self.d), jnp.float64).astype(jnp.float32)
            x = emb[tok[None, :], n.astype(jnp.int32)]
            for _ in range(self.layers):
                x = Layer(self.d, self.heads)(x)
            y = nn.LayerNorm(param_dtype=jnp.float64, dtype=jnp.float32)(x)
            if a.cy:
                y = y + 1j * nn.Dense(self.d, param_dtype=jnp.float64, dtype=jnp.float32, name="y_im",
                                      kernel_init=nn.initializers.zeros)(y)
            yu, yd = y[:, :Ns], y[:, Ns:]
            if a.center:   # remove the part of the features common to all occupied sites -> no constant channel in the backflow
                nu, nd = n[:, :Ns, None].astype(jnp.float32), n[:, Ns:, None].astype(jnp.float32)
                yu = yu - (nu * yu).sum(1, keepdims=True) / g_.Nup
                yd = yd - (nd * yd).sum(1, keepdims=True) / g_.Ndn
            W = self.param("W", nn.initializers.normal(1e-2 / np.sqrt(self.d)), (2, NW, self.d), jnp.float64).astype(jnp.float32)
            lam = self.param("lam", nn.initializers.constant(0.5), (), jnp.float64).astype(jnp.float32)
            env = jnp.exp(-jnp.abs(lam) * WD)
            Wc = csum((W[0] * env[:, None]).T, (W[1] * env[:, None]).T).T[DID]        # (Ns, Ns, d)
            F0 = self.param("f0", lambda k, s: jnp.stack([jnp.asarray(F0SEED.real), jnp.asarray(F0SEED.imag)])
                            + 1e-3 * jax.random.normal(k, s), (2, NW)).astype(jnp.float32)
            f0 = csum(F0[0], F0[1])[DID]
            f = f0[None] + jnp.einsum("ija,bia,bja->bij", Wc, yu, yd)
            if a.nomean:
                nu, nd = n[:, :Ns, None].astype(jnp.float32), n[:, Ns:, None].astype(jnp.float32)
                mu_, md_ = (nu * yu).sum(1) / g_.Nup, (nd * yd).sum(1) / g_.Ndn
                f = f - jnp.einsum("ija,ba->bij", Wc, mu_ * md_)

            def one(fb, nb):
                iu = jnp.nonzero(nb[:Ns], size=g_.Nup)[0]; idn = jnp.nonzero(nb[Ns:], size=g_.Ndn)[0]
                s, ld = jnp.linalg.slogdet(fb[iu][:, idn])
                return ld + jnp.log(s)
            out = jax.vmap(one)(f.astype(jnp.complex64), n)
            if g_.a0.any():
                out = out + 1j * (n[:, Ns:].astype(jnp.float32) @ QR)
            return out.reshape(shp)
    return SBPJ(a.d, a.layers, a.heads)


def export_std(params, g_):
    """window parameters -> nqs_sbp.py parameter dict for cluster g_ (identical log psi)"""
    P = jax.tree_util.tree_map(np.asarray, flax.serialization.to_state_dict(params))
    out = jax.tree_util.tree_map(lambda v: v, P)
    for k in P:
        if k.startswith("Layer_"):
            out[k]["attn"] = P[k]["attn"] @ g_.PA.T.astype(np.float64)
    lam = abs(float(P["lam"])); env = np.exp(-lam * WDIST)
    Wcl = ((P["W"][0] + 1j * P["W"][1]) * env[:, None]).T @ g_.PC.T         # (d, Ns)
    dist_c = np.zeros(g_.Ns); dist_c[g_.DID[0]] = g_.DIST[0]              # torus distance per class (row i = 0)
    Wstd = (Wcl / np.exp(-lam * dist_c)[None, :]).T                          # nqs_sbp applies exp(-lam DIST) itself
    out["W"] = np.stack([Wstd.real, Wstd.imag])
    f0 = (P["f0"][0] + 1j * P["f0"][1]) @ g_.PC.T
    out["f0"] = np.stack([f0.real, f0.imag])
    return out


def import_std(std, gs_, params):
    """nqs_sbp.py parameter dict of torus gs_ -> window parameters (exact for gs_ itself)"""
    P = jax.tree_util.tree_map(np.asarray, flax.serialization.to_state_dict(params))
    out = {}
    for k, v in P.items():
        if k.startswith("Layer_"):
            out[k] = jax.tree_util.tree_map(np.asarray, dict(std[k]))
            out[k]["attn"] = gs_.to_window(np.asarray(std[k]["attn"]), False)
        elif k in ("W", "f0"):
            continue
        else:
            out[k] = jax.tree_util.tree_map(np.asarray, std[k]) if k in std else v
    lam = abs(float(std["lam"]))
    dist_c = np.zeros(gs_.Ns); dist_c[gs_.DID[0]] = gs_.DIST[0]
    Wsrc = (std["W"][0] + 1j * std["W"][1]) * np.exp(-lam * dist_c)[:, None]   # envelope included, (Ns, d)
    Ww = gs_.to_window(Wsrc.T, True).T / np.exp(-lam * WDIST)[:, None]         # (NW, d), envelope removed per image
    out["W"] = np.stack([Ww.real, Ww.imag])
    f0 = gs_.to_window(std["f0"][0] + 1j * std["f0"][1], True)
    out["f0"] = np.stack([f0.real, f0.imag])
    return flax.serialization.from_state_dict(params, out)


# ---------------------------------------------------------------- states
HS, VS = [], []
for i, g_ in enumerate(G):
    hi, H = hamiltonian(g_)
    gr = nk.graph.Grid([g_.Lx, g_.Ly], pbc=True)
    sa = nk.sampler.MetropolisFermionHop(hi, graph=gr, n_chains=a.chains, spin_symmetric=True, sweep_size=g_.Ns)
    VS.append(nk.vqs.MCState(sa, make_model(g_), n_samples=a.ns, n_discard_per_chain=a.discard, seed=a.seed,
                             sampler_seed=2 + i, chunk_size=a.chunk))
    HS.append(H)
params = VS[0].parameters
if a.initjoint:
    params = flax.serialization.from_state_dict(params, flax.serialization.msgpack_restore(open(a.initjoint, "rb").read())["params"])
elif a.init:
    gi = tuple(int(v) for v in a.initgeo.split(","))
    gsrc = Geo(gi[0], gi[1], 1, 1, gi[2], gi[3])
    params = import_std(flax.serialization.msgpack_restore(open(a.init, "rb").read())["params"], gsrc, params)
    if a.pad == "edge":   # continue the tables beyond the source range with the value at the clamped displacement
        cx, cy = gi[0] // 2, gi[1] // 2
        idx = {tuple(w): i for i, w in enumerate(WIN)}
        src = np.array([idx[(int(np.clip(w[0], -cx, cx)), int(np.clip(w[1], -cy, cy)))] for w in WIN])
        pd = jax.tree_util.tree_map(np.asarray, flax.serialization.to_state_dict(params))
        for k in pd:
            if k.startswith("Layer_"): pd[k]["attn"] = pd[k]["attn"][..., src]
        pd["W"] = pd["W"][:, src, :]; pd["f0"] = pd["f0"][:, src]
        params = flax.serialization.from_state_dict(params, pd)
        print("pad edge:", int((src != np.arange(NW)).sum()), "window points filled", flush=True)
if a.export:   # write the nqs_sbp.py-format state of one cluster and exit
    ge = Geo(*[int(v) for v in a.export.split(",")])
    open(f"{a.tag}_{ge.name}.mpack", "wb").write(flax.serialization.msgpack_serialize({"params": export_std(params, ge)}))
    print("exported", f"{a.tag}_{ge.name}.mpack"); raise SystemExit
for v in VS:
    v.parameters = params
    v.sample(n_discard_per_chain=64)
P = int(sum(x.size for x in jax.tree_util.tree_leaves(params)))
print(f"window {2 * RX + 1}x{2 * RY + 1}, clusters {[g_.name for g_ in G]}, weights {W8}, parameters: {P}", flush=True)

# ---------------------------------------------------------------- training
from functools import partial
from jax.flatten_util import ravel_pytree
_, unravel = ravel_pytree(params)
sched = (optax.join_schedules([optax.constant_schedule(a.lr), optax.exponential_decay(a.lr, a.decay, a.decayfac, end_value=a.lr * a.decayfac)],
                              [max(a.iters - a.decay, 0)]) if a.decay else a.lr)
opt = optax.sgd(sched); ostate = opt.init(params)


@partial(jax.jit, static_argnames=("fun", "chunk"))
def _rows(fun, pars, mstate, smp, El, m, chunk):   # NetKet _prepare_input with mass m = w / M per sample
    J = nk.jax.jacobian(fun, pars, smp, mstate, mode="complex", dense=True, center=True, chunk_size=chunk)   # (M, 2, P)
    O = jax.lax.collapse(J * jnp.sqrt(m), 0, 2)
    dv = 2.0 * (El - jnp.mean(El)) * jnp.sqrt(m)
    return O, jax.lax.collapse(jnp.stack([dv.real, dv.imag], -1), 0, 2)


@jax.jit
def _solve(O, dv, shift):   # minSR / NTK: dp = O^T (O O^T + shift)^-1 dv (real parameters, complex mode)
    T = O @ O.T + shift * jnp.eye(O.shape[0], dtype=O.dtype)
    return O.T @ jax.scipy.linalg.cho_solve(jax.scipy.linalg.cho_factor(T), dv)


def rows(v, H, w):
    El = v.local_estimators(H)
    st = nk.stats.statistics(El.reshape(v.samples.shape[:-1]))
    smp = jax.lax.collapse(v.samples, 0, v.samples.ndim - 1)
    O, dv = _rows(v._apply_fun, v.parameters, v.model_state, smp, El.reshape(-1), w / smp.shape[0], a.chunkbwd or None)
    return O, dv, st


t0 = time.time(); ck = a.tag + ".ckpt"; start = 0; hist = []
if a.resume and os.path.exists(ck):
    cd = pickle.load(open(ck, "rb"))
    params = jax.tree_util.tree_map(jnp.asarray, cd["params"]); ostate = jax.tree_util.tree_map(jnp.asarray, cd["opt"])
    start, hist = cd["step"], cd["hist"]
    for v in VS:
        v.parameters = params; v.sample(n_discard_per_chain=64)
    print(f"resumed from {ck} at it {start}", flush=True)
for it in range(start, a.iters):
    Os, dvs, sts = [], [], []
    for v, H, w in zip(VS, HS, W8):
        v.parameters = params
        O, dv, st = rows(v, H, w); Os.append(O); dvs.append(dv); sts.append(st)
    E = [float(s.mean.real) for s in sts]
    if np.all(np.isfinite(E)):
        upd = _solve(jnp.concatenate(Os), jnp.concatenate(dvs), a.shift)
        u, ostate = opt.update(unravel(upd), ostate, params)
        params = optax.apply_updates(params, u)
    hist.append(E)
    if (it + 1) % a.every == 0 or it + 1 == a.iters:
        h = np.array(hist[-a.every:])
        print(f"it {it + 1}: " + "  ".join(f"{g_.name} E={h[:, k].mean():.5f} min={np.nanmin(h[:, k]):.5f} ({h[:, k].mean() / g_.Ns:.5f}/site)"
                                           for k, g_ in enumerate(G)) + f"  nan={int(np.isnan(np.array(hist)).sum())} ({time.time() - t0:.0f}s)", flush=True)
        gg = lambda t: jax.tree_util.tree_map(np.asarray, jax.device_get(t))
        pickle.dump(dict(params=gg(params), opt=gg(ostate), step=it + 1, hist=hist), open(ck + ".tmp", "wb"))
        os.replace(ck + ".tmp", ck)
if a.iters:
    open(a.tag + ".mpack", "wb").write(flax.serialization.msgpack_serialize({"params": jax.tree_util.tree_map(np.asarray, flax.serialization.to_state_dict(params))}))
    for g_ in G:
        open(f"{a.tag}_{g_.name}.mpack", "wb").write(flax.serialization.msgpack_serialize({"params": export_std(params, g_)}))

# ---------------------------------------------------------------- evaluation per cluster
res = dict(model="sbp_joint", clusters=CL, weights=W8, window=[RX, RY], d=a.d, layers=a.layers, heads=a.heads, P=P,
           tp=a.tp, tpp=a.tpp, U=a.U, dw=a.dw, iters=a.iters, ns=a.ns, res=[])
for v, H, g_ in zip(VS, HS, G):
    v.parameters = params
    npart = max(1, a.neval // a.evalpart); v.n_samples = min(a.neval, a.evalpart); st = []
    for _ in range(npart):
        v.reset(); st.append(v.expect(H))
    Em = np.mean([complex(x.mean).real for x in st]); dE = np.sqrt(np.sum([float(x.error_of_mean) ** 2 for x in st])) / npart
    vE = np.mean([float(x.variance) for x in st]); Rh = max(float(x.R_hat) for x in st)
    r = dict(cluster=g_.name, Lx=g_.Lx, Ly=g_.Ly, Nup=g_.Nup, Ndn=g_.Ndn, phx=g_.phx, phy=g_.phy, E=Em, dE=dE, varE=vE,
             e_site=Em / g_.Ns, R_hat=Rh)
    res["res"].append(r); print(json.dumps(r), flush=True)
res["time"] = time.time() - t0; res["hist"] = hist[::5]
json.dump(res, open(a.tag + ".json", "w"))
