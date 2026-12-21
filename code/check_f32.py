"""float32 vs float64 on identical configurations for a finished VAFQMC-par run (Sorella ansatz, --mf):
E_L, sign, log|w|, H2_L (and J_L with twist). usage: VAFQMC_QR=2 python check_f32.py TAG [chains=256] [burn=200]
Reads TAG.json (model) and TAG.pkl (theta); samples with the float32 sweep, evaluates both precisions on the same fields."""
import sys, os, json, pickle, time
import numpy as np, jax, jax.numpy as jnp
jax.config.update("jax_enable_x64", True)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from vafqmc import hopping, make_funcs
from vafqmc_ising import make_sweep
from vafqmc_mf import make_builder

tag = sys.argv[1]; nch = int(sys.argv[2]) if len(sys.argv) > 2 else 256; burn = int(sys.argv[3]) if len(sys.argv) > 3 else 200
r = json.load(open(tag + ".json")); th = jax.tree_util.tree_map(jnp.asarray, pickle.load(open(tag + ".pkl", "rb")))
Lx, Ly, nu, nd, U, A = r["Lx"], r["Ly"], r["Nup"], r["Ndn"], r["U"], r["A"]; N = Lx * Ly
td = r.get("twist_dir", "x")
hk = dict(apbcx=r["apbcx"], apbcy=r.get("apbcy", False), **({"A": A} if td == "x" else {"Ay": A, "ddir": "y"}))
_, build = make_builder(Lx, Ly, nu, nd, U, r["L"], r["tau"], r["tp"], r["tpp"], r["apbcx"], A, apbcy=r.get("apbcy", False),
                        stripe=r.get("stripe", 0), stripe_dir=r.get("stripe_dir", "x"), twist_dir=td, af_off=r.get("af_off", False))
p64 = build(th)
h = hopping(Lx, Ly, r["tp"], r["tpp"], **hk); dh = hopping(Lx, Ly, r["tp"], r["tpp"], deriv=True, **{k: v for k, v in hk.items() if k != "ddir"}, ddir=td) if A else None
c32 = lambda t: jax.tree_util.tree_map(lambda x: x.astype(jnp.float32), t)
p32 = c32(p64)
h32 = h.astype(np.complex64 if np.iscomplexobj(h) else np.float32); dh32 = None if dh is None else dh.astype(np.complex64)
sweep = jax.jit(make_sweep())
key = jax.random.PRNGKey(7); key, k = jax.random.split(key)
xs = jnp.where(jax.random.bernoulli(k, 0.5, (nch, 2, r["L"], N)), 1.0, -1.0).astype(jnp.float32)
t0 = time.time()
for _ in range(burn):
    key, k = jax.random.split(key); xs, acc = sweep(k, p32, xs)
print(f"{tag}: {Lx}x{Ly} {nu}+{nd} A={A} L={r['L']} tau={r['tau']} QR={os.environ.get('VAFQMC_QR', '0')}; {nch} chains, burn {burn} ({time.time()-t0:.0f}s, acc {float(acc):.2f})", flush=True)
out = {}
for name, p, hh, dd, dt in (("f64", p64, h, dh, jnp.float64), ("f32", p32, h32, dh32, jnp.float32)):
    el, _, _ = make_funcs(jnp.asarray(hh), U, 0.0, None if dd is None else jnp.asarray(dd))
    x = xs.astype(dt)
    e, h2, sg, lw = jax.jit(jax.vmap(lambda xx: el.h2(p, xx)))(x)
    res = dict(e=np.asarray(e, np.complex128), h2=np.asarray(h2, np.complex128), sg=np.asarray(sg, np.complex128), lw=np.asarray(lw, np.float64))
    if A:
        res["j"] = np.asarray(jax.jit(jax.vmap(lambda xx: el.jloc(p, xx)[0]))(x), np.complex128)
    out[name] = res
a, b = out["f64"], out["f32"]
def dev(k):
    d = np.abs(a[k] - b[k]); return np.max(d), np.median(d)
flips = int(np.sum(np.real(a["sg"]) * np.real(b["sg"]) < 0))
print(f"sign flips: {flips} of {nch}")
for k in ("e", "h2", "lw") + (("j",) if A else ()):
    mx, md = dev(k); print(f"|{k}_f64 - {k}_f32|: max {mx:.3e}, median {md:.3e}  (typical |{k}| {np.median(np.abs(a[k])):.3g})")
rel_w = np.abs(np.exp(b["lw"] - a["lw"]) - 1); print(f"weight ratio |w32/w64 - 1|: max {rel_w.max():.2e}, median {np.median(rel_w):.2e}")
for nm, rr in (("f64", a), ("f32", b)):
    w = np.real(rr["sg"]); E = np.sum(np.real(rr["e"] * rr["sg"])) / w.sum(); H2 = np.sum(np.real(rr["h2"] * rr["sg"])) / w.sum()
    print(f"{nm}: E over these samples {E:.5f}, <H2>-E^2 {H2 - E**2:.4f}, <s> {w.mean():.3f}")
