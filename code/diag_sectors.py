"""Particle-number sector content of U(x)|BCS> per sampled configuration (Nambu VAFQMC): from the Nq phase values
a_q = det(L^+ D_q R) e^{i phi_q Ns} (phi_q = pi q / Nq, only even N) the DFT gives c_m = sum_{N = 2m mod 2Nq} c_N, i.e. the sector
amplitudes aliased modulo 2 Nq. Prints the mean relative weight |c_N| / |c_N0| as a function of N - N0 (wrapped to [-Nq, Nq)) over
configurations sampled with the projected weight (make_sweep_proj) -> how much weight sits where a smaller Nq would alias.
usage: VAFQMC_QR=2 python diag_sectors.py PKL Lx Ly N0 U tau L Nq [chains=32] [burn=10] [apbcx=0] [tp=0] [tpp=0]"""
import sys, os, time
import numpy as np, jax, jax.numpy as jnp
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pickle
import vafqmc_nambu as vn

a = sys.argv
pkl, Lx, Ly, N0, U, tau, L, Nq = a[1], int(a[2]), int(a[3]), int(a[4]), float(a[5]), float(a[6]), int(a[7]), int(a[8])
nch = int(a[9]) if len(a) > 9 else 32; burn = int(a[10]) if len(a) > 10 else 10; apb = bool(int(a[11])) if len(a) > 11 else False
tp = float(a[12]) if len(a) > 12 else 0.0; tpp = float(a[13]) if len(a) > 13 else 0.0
Ns = Lx * Ly
th = jax.tree_util.tree_map(jnp.asarray, pickle.load(open(pkl, "rb")))
TWX, TWY = (float(t) for t in os.environ.get("TWIST", "0,0").split(","))
_, build = vn.nambu_builder(Lx, Ly, N0, U, L, tau, tp, tpp, apb, 2 * np.pi * TWX / Lx, Ay=2 * np.pi * TWY / Ly,
                            wind=(int(np.round(2 * TWX)), int(np.round(2 * TWY))))
p = jax.tree_util.tree_map(lambda x: x.astype(jnp.float32), build(th))
sweep = vn.make_sweep_proj(N0, Nq, cchunk=min(32, nch), K=12)
key = jax.random.PRNGKey(5); key, k = jax.random.split(key)
xs = jnp.where(jax.random.bernoulli(k, 0.5, (nch, 2, L, Ns)), 1.0, -1.0).astype(jnp.float32)
phis = jnp.pi * jnp.arange(Nq) / Nq

@jax.jit
def amps(xx):
    R, lr, sr = vn.propagate(p, xx[1]); Lm, ll, sl = vn.propagate(p, xx[0]); Lh = Lm.conj().T
    def one(phi):
        dq = jnp.concatenate([jnp.full((Ns,), jnp.exp(1j * phi)), jnp.full((Ns,), jnp.exp(-1j * phi))]).astype(R.dtype)
        s, ld = jnp.linalg.slogdet(Lh @ (dq[:, None] * R))
        return ld + jnp.log(s) + 1j * phi * Ns
    lw = jax.vmap(one)(phis).astype(jnp.complex128)
    aq = jnp.exp(lw - jnp.max(jnp.real(lw)))
    m = jnp.arange(Nq)
    return jnp.exp(-2j * jnp.pi * m[:, None] * jnp.arange(Nq)[None, :] / Nq) @ aq / Nq      # c_m, N = 2m mod 2Nq

t0 = time.time()
for it in range(burn):
    key, k = jax.random.split(key); xs, acc = sweep(k, p, xs)
    print(f"sweep {it + 1}: acc {float(acc):.3f} ({time.time() - t0:.0f}s)", flush=True)
c = np.asarray(jax.vmap(amps)(xs))                                   # (nch, Nq)
m0 = (N0 // 2) % Nq
dN = np.array([2 * (((m - m0 + Nq // 2) % Nq) - Nq // 2) for m in range(Nq)])
rel = np.abs(c) / np.abs(c[:, m0:m0 + 1])
order = np.argsort(dN)
print(f"{pkl}: {Lx}x{Ly} N0={N0} Nq={Nq}, {nch} configs sampled with |w_proj|; relative sector amplitude |c_N|/|c_N0| (mean, max over configs):")
for j in order:
    print(f"  N - N0 = {dN[j]:+4d}: mean {rel[:, j].mean():.3e}  max {rel[:, j].max():.3e}")
