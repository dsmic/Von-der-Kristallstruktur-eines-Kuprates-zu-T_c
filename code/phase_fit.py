"""Fit a neural phase Phi(x) to the twist response on a fixed psi0 sample set (dump from nqs_sbp.py --phaseresp --prdump).
Maximize S(Phi) = Re < sum_conn r (D + Phi(x') - Phi(x))^2 >  (concave in Phi; S<0), rho = -S/(4N).
Phi: periodic CNN on (n_up, n_dn, doublon) channels, global sum, made odd under x-mirror and even under spin swap.
Train/test split: rho on the held-out half is the honest (variational-in-expectation) value; train value shows overfit.
Usage: python code/phase_fit.py dump.npz [--ch 16 --layers 3 --k 3 --steps 3000 --lr 3e-3]
"""
import argparse
import json
import time

import flax.linen as nn
import jax
import jax.numpy as jnp
import numpy as np
import optax

p = argparse.ArgumentParser()
p.add_argument("dump"); p.add_argument("--ch", type=int, default=16); p.add_argument("--layers", type=int, default=3)
p.add_argument("--k", type=int, default=3); p.add_argument("--steps", type=int, default=3000)
p.add_argument("--lr", type=float, default=3e-3); p.add_argument("--batch", type=int, default=1024)
p.add_argument("--seed", type=int, default=0)
a = p.parse_args()
d = np.load(a.dump); Lx, Ly = int(d["Lx"]), int(d["Ly"]); Ns = Lx * Ly
x, xp, r, D = d["x"], d["xp"], d["r"].real.astype(np.float32), d["D"].astype(np.float32)
n = len(x); half = n // 2
print(f"{n} samples, {xp.shape[1]} conns, {Lx}x{Ly}", flush=True)


class Phi(nn.Module):
    @nn.compact
    def __call__(self, occ):                       # occ (..., 2Ns) -> (...)
        sh = occ.shape[:-1]
        o = occ.reshape(-1, 2, Ly, Lx).astype(jnp.float32)
        h = jnp.stack([o[:, 0], o[:, 1], o[:, 0] * o[:, 1]], -1)      # (B, Ly, Lx, 3)
        pd = a.k // 2
        for _ in range(a.layers):
            h = jnp.pad(h, ((0, 0), (pd, pd), (pd, pd), (0, 0)), mode="wrap")
            h = nn.gelu(nn.Conv(a.ch, (a.k, a.k), padding="VALID")(h))
        return nn.Dense(1)(h).sum((1, 2, 3)).reshape(sh)


def sym(f, occ):   # odd under x-mirror, even under spin swap
    o = occ.reshape(occ.shape[:-1] + (2, Ly, Lx))
    mir = o[..., (-jnp.arange(Lx)) % Lx]
    sw = o[..., ::-1, :, :]; swm = mir[..., ::-1, :, :]
    fl = lambda z: z.reshape(occ.shape)
    return 0.5 * (f(occ) + f(fl(sw)) - f(fl(mir)) - f(fl(swm)))


model = Phi()
params = model.init(jax.random.PRNGKey(a.seed), jnp.zeros((1, 2 * Ns)))


def S_of(params, xb, xpb, rb, Db):
    f = lambda z: model.apply(params, z)
    px = sym(f, xb); pxp = sym(f, xpb.reshape(-1, 2 * Ns)).reshape(xpb.shape[:2])
    k = Db + pxp - px[:, None]
    return (rb * k ** 2).sum(1).mean()


opt = optax.adam(optax.cosine_decay_schedule(a.lr, a.steps, 0.05)); st = opt.init(params)


@jax.jit
def step(params, st, xb, xpb, rb, Db):
    S, g = jax.value_and_grad(lambda q: -S_of(q, xb, xpb, rb, Db))(params)
    u, st = opt.update(g, st, params)
    return optax.apply_updates(params, u), st, -S


evalS = jax.jit(S_of)


def full(params, lo, hi):
    vals = [float(evalS(params, x[i:i + 512], xp[i:i + 512], r[i:i + 512], D[i:i + 512])) * len(x[i:i + 512])
            for i in range(lo, hi, 512)]
    return sum(vals) / (hi - lo)


S0 = (r * D ** 2).sum(1)
rf_tr, rf_te = -S0[:half].mean() / (4 * Ns), -S0[half:].mean() / (4 * Ns)
rng = np.random.default_rng(a.seed); t0 = time.time()
for it in range(a.steps + 1):
    if it % 500 == 0:
        tr, te = -full(params, 0, half) / (4 * Ns), -full(params, half, n) / (4 * Ns)
        print(f"step {it}: rho train {tr:.5f} (frozen {rf_tr:.5f})  test {te:.5f} (frozen {rf_te:.5f})  ({time.time() - t0:.0f}s)",
              flush=True)
    if it == a.steps:
        break
    idx = rng.integers(0, half, a.batch)
    params, st, _ = step(params, st, x[idx], xp[idx], r[idx], D[idx])
# per-sample test values for an error bar (paired with frozen)
f = lambda z: model.apply(params, z)
vals = []
for i in range(half, n, 512):
    xb, xpb = x[i:i + 512], xp[i:i + 512]
    px = sym(f, xb); pxp = sym(f, xpb.reshape(-1, 2 * Ns)).reshape(xpb.shape[:2])
    vals.append(np.asarray((r[i:i + 512] * (D[i:i + 512] + pxp - px[:, None]) ** 2).sum(1)))
vals = np.concatenate(vals) / (-4 * Ns); dv = vals - (-S0[half:] / (4 * Ns))
res = dict(dump=a.dump, ch=a.ch, layers=a.layers, k=a.k, steps=a.steps, P=int(sum(v.size for v in jax.tree_util.tree_leaves(params))),
           rho_frozen=float(rf_te), rho_test=float(vals.mean()), drho_test=float(vals.std() / np.sqrt(len(vals))),
           gain=float(-dv.mean()), dgain=float(dv.std() / np.sqrt(len(dv))), rho_train=float(tr))
print(json.dumps(res), flush=True)
