"""Benchmark: Ising sweep + loss/grad on 4x8 L4, chains sharded over NDEV host CPU devices (GSPMD), vs 1 device.
usage: python bench_ndev.py NDEV CHAINS"""
import os, sys, time
nd, nch = int(sys.argv[1]), int(sys.argv[2])
os.environ["XLA_FLAGS"] = os.environ.get("XLA_FLAGS", "") + f" --xla_force_host_platform_device_count={nd}"
os.environ["JAX_PLATFORMS"] = "cpu"
import numpy as np, jax, jax.numpy as jnp
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from vafqmc import hopping, init_params, make_funcs, make_loss
from vafqmc_ising import make_sweep
h = hopping(4, 8); N = 32; L = 4
p = init_params(h, 14, 14, 8.0, L, 0.5, Lx=4); p["a"] = jnp.full((L, N), np.arccosh(np.exp(0.125 * 4)))
eloc, logdens, _ = make_funcs(h, 8.0)
sweep = make_sweep(); loss = make_loss(eloc, min(512, nch // nd))
if nd > 1:   # per-device partial sums via shard_map, ratio outside
    from jax import lax
    mesh0 = Mesh(np.array(jax.devices()), ("d",))
    def parts(params, xs, lws):
        n = xs.shape[0]; ch = min(512, n)
        f = jax.checkpoint(jax.vmap(eloc, in_axes=(None, 0)), prevent_cse=False)
        el, sg, lw = lax.map(lambda xc: f(params, xc), xs.reshape(n // ch, ch, *xs.shape[1:]))
        el, sg, lw = el.reshape(-1), sg.reshape(-1), lw.reshape(-1)
        rw = jnp.exp(lw - lax.stop_gradient(lws))
        return lax.psum(jnp.sum(jnp.real(el * sg) * rw), "d"), lax.psum(jnp.sum(jnp.real(sg) * rw), "d")
    pm = jax.shard_map(parts, mesh=mesh0, in_specs=(P(), P("d"), P("d")), out_specs=(P(), P()), check_vma=False)
    def loss(params, xs, lws):
        a_, b_ = pm(params, xs, lws); return a_ / b_, (a_, b_, b_)
vg = jax.jit(jax.value_and_grad(loss, has_aux=True))
lw = jax.jit(jax.vmap(lambda pp, x: logdens(pp, x) + 0.5 * jnp.sum(x ** 2), in_axes=(None, 0)))
xs = jnp.where(jax.random.bernoulli(jax.random.PRNGKey(0), 0.5, (nch, 2, L, N)), 1.0, -1.0)
if nd > 1:
    mesh = Mesh(np.array(jax.devices()), ("d",)); xs = jax.device_put(xs, NamedSharding(mesh, P("d")))
key = jax.random.PRNGKey(1)
xs, _ = sweep(key, p, xs); jax.block_until_ready(xs)
(E, _), g = vg(p, xs, lw(p, xs)); jax.block_until_ready(g)
t = time.time()
for i in range(5): key, k = jax.random.split(key); xs, acc = sweep(k, p, xs)
jax.block_until_ready(xs); ts = (time.time() - t) / 5
t = time.time()
for i in range(3): (E, _), g = vg(p, xs, lw(p, xs))
jax.block_until_ready(g); tg = (time.time() - t) / 3
print(f"ndev {nd} chains {nch}: sweep {ts:.2f} s, loss+grad {tg:.2f} s, E {float(E):.3f}", flush=True)
