"""GPU (JAX) version of the exact diagonalisation solver cdmft_k.py: 24 bath spin orbitals, 1.5e8 states, for cards with 8 GB. Same basis, Hamiltonian, loop, lattice and stiffness.
Memory: Lanczos with two vectors on the card (w = H v - b v_old overwrites v_old piece by piece), the ground state from a second pass with the stored coefficients (one more vector): 3 x 1.2 GB + 0.6 GB for the
states, during the Green's functions 3 x 1.2 GB + 2 x 0.6 GB. Matrix elements on the fly in pieces of CHUNK states. Environment: NBK (3), WC, ITER, MIX, REAL (64 or 32: precision of the vectors), CHUNK (2^21).
Usage: as cdmft.py; OUT.ckpt keeps the bath of the running iteration, a new start continues from it. Tests: python cdmft_gpu.py test [NBK] (against cdmft_k.py), python cdmft_gpu.py speed [NBK]."""
import warnings; warnings.simplefilter("ignore")
import os, sys, json, time
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
for k, v in (("ANDERSON", "4"), ("TOL", "1e-3"), ("MIX", ".8")): os.environ.setdefault(k, v)   # Hg with 16 bath orbitals: 6 instead of 15 iterations, same rho (0.0444)
import numpy as np, numba as nb, jax, jax.numpy as jnp
from functools import partial
import cdmft as c, cdmft_k as ck
jax.config.update("jax_enable_x64", True)
RE = jnp.float32 if os.environ.get("REAL", "64") == "32" else jnp.float64; CH = int(os.environ.get("CHUNK", 1 << 21)); U4 = np.uint32
@nb.njit(cache=True)
def basis(no, m, Q, pc, ql, qh, chunk):   # as cdmft_k.basis, from sorted lists of the lower words; padded with 0 (never a valid state) to a multiple of chunk
    nlo = 1 << min(no, 16); nhi = 1 << max(no - 16, 0); grp = np.zeros((18, 4), np.int64); rank = np.zeros(1 << 16, np.int32); L = np.zeros((18, 4, 13000), np.uint32)
    for s in range(nlo): a, b = pc[s], ql[s]; rank[s] = grp[a, b]; L[a, b, grp[a, b]] = s; grp[a, b] += 1
    base = np.zeros(nhi, np.int32); d = 0
    for h in range(nhi):
        r = m - pc[h]
        if 0 <= r <= 16: base[h] = d; d += grp[r, Q ^ qh[h]]
    st = np.zeros((d + chunk - 1) // chunk * chunk, np.uint32)
    for h in range(nhi):
        r = m - pc[h]
        if 0 <= r <= 16:
            q = Q ^ qh[h]
            for i in range(grp[r, q]): st[base[h] + i] = (h << 16) | L[r, q, i]
    return st, base, rank, d
odd = lambda x: (jax.lax.population_count(x) & U4(1)).astype(bool)
ranked = lambda s, base, rank: base[s >> U4(16)] + rank[s & U4(65535)]
def element(v, s2, on, neg, base, rank):   # +- v[position of s2] where on, else 0
    x = v[jnp.where(on, ranked(s2, base, rank), 0)]; return jnp.where(on, jnp.where(neg, -x, x), 0)
@partial(jax.jit, static_argnums=0, donate_argnums=2)
def hstep(masks, v, vo, b, S, dlo, dhi, t, U):   # vo <- H v - b vo; returns it and v.(H v - b vo)
    st, base, rank = S; hop, two = masks
    def piece(i, carry):
        vo, a = carry; k = i * CH; s = jax.lax.dynamic_slice(st, (k,), (CH,)); x = jax.lax.dynamic_slice(v, (k,), (CH,)); o = jax.lax.dynamic_slice(vo, (k,), (CH,))
        na, nd = (jax.lax.population_count(s & U4(m)).astype(RE) for m in (15, 240)); y = (dlo[s & U4(65535)] + dhi[s >> U4(16)] + U * na - .25 * U * na * nd) * x - b * o
        for p, (f, w) in enumerate(hop): f = U4(f); q = s & f; y += t[p] * element(v, s ^ f, (q != 0) & (q != f), odd(s & U4(w)), base, rank)
        z = 0.
        for f, g, w in two: f, g = U4(f), U4(g); q, r = s & f, s & g; z += element(v, s ^ f ^ g, (q != 0) & (q != f) & (r != 0) & (r != g), odd(s & U4(w)), base, rank)
        y = jnp.where(s != 0, y - .25 * U * z, 0).astype(RE); return jax.lax.dynamic_update_slice(vo, y, (k,)), a + jnp.sum(y.astype(jnp.float64) * x)
    return jax.lax.fori_loop(0, len(st) // CH, piece, (vo, jnp.zeros((), jnp.float64)))
@partial(jax.jit, donate_argnums=0)
def orth(w, v, a): w = (w - a * v).astype(RE); return w, jnp.sqrt(jnp.sum(w.astype(jnp.float64) ** 2))
scale = jax.jit(lambda w, f: (w * f).astype(RE), donate_argnums=0)
axpy = jax.jit(lambda x, f, w: (x + f * w).astype(RE), donate_argnums=0)
norm = jax.jit(lambda v: jnp.sqrt(jnp.sum(v.astype(jnp.float64) ** 2)))
noisy = jax.jit(lambda v, key, f: (v + f * jax.random.normal(key, v.shape, jnp.float32)).astype(RE), donate_argnums=0)
@partial(jax.jit, static_argnums=0)
def create(ops, st2, S, v):   # sum_o co psi_o^(dag) |v> in the sector st2; ops: (orbital, dag, co)
    _, base, rank = S
    def piece(s2):
        y = jnp.zeros(CH, RE)
        for o, dag, co in ops: bit = U4(1 << o); y += co * element(v, s2 ^ bit, (((s2 & bit) != 0) == dag) & (s2 != 0), odd(s2 & U4((1 << o) - 1)), base, rank)
        return y
    return jax.lax.map(piece, st2.reshape(-1, CH)).ravel()
@jax.jit
def occupations(st, v):
    def piece(x): s, u = x; p = u.astype(jnp.float64) ** 2; return jnp.stack([jnp.sum(jnp.where((s >> U4(o)) & U4(1) == 1, p, 0)) for o in range(8)])
    return jnp.sum(jax.lax.map(piece, (st.reshape(-1, CH), v.reshape(-1, CH))), 0)
class Impurity:
    def __init__(self, nbath): self.no = 8 + nbath; self.v = None; self.lab = None; self.S = None
    def sector(self, m, Q): st, base, rank, d = basis(self.no, m, Q, self.pc, self.ql, self.qh, CH); self.dim = d; return tuple(jnp.asarray(x) for x in (st, base, rank))
    def H(self, S, v, vo, b, bare=False): return hstep(self.masks, v, vo, b, S, *(self.zero if bare else self.one), self.U)
    def ground(self, S, v0, nmax=400, tol=3e-6):
        v0 = noisy(jnp.zeros(len(S[0]), RE), jax.random.PRNGKey(1), 1.) if v0 is None else noisy(v0, jax.random.PRNGKey(2), 1e-3 / np.sqrt(self.dim)); v0 = jnp.where(S[0] != 0, v0, 0); v0 = scale(v0, 1 / norm(v0))
        v, w, be = v0 + 0, jnp.zeros_like(v0), []; al = []; b = 0.
        for i in range(nmax):
            w, a = self.H(S, v, w, b); w, b = orth(w, v, a); b = float(b); al.append(float(a)); T = lambda: np.linalg.eigh(np.diag(al) + np.diag(be, 1) + np.diag(be, -1))
            if i % 5 == 4 or b < 1e-10:
                e, y = T(); r = abs(b * y[-1, 0])
                if r < tol or i >= nmax - 5 or b < 1e-10: break
            be.append(b); v, w = scale(w, 1 / b), v
        del v, w; y = y[:, 0]; v, w = v0 + 0, jnp.zeros_like(v0); x = scale(v0, y[0])
        for i in range(len(al) - 1): w, _ = self.H(S, v, w, be[i - 1] if i else 0.); w, _ = orth(w, v, al[i]); v, w = scale(w, 1 / be[i]), v; x = axpy(x, y[i + 1], v)
        del v, w; return float(e[0]), scale(x, 1 / norm(x)), float(r), 2 * len(al) - 1
    def cfrac(self, S, o, n):
        b0 = float(norm(o)); al, be = [], []
        if b0 < 1e-12: return 0., np.zeros(1), np.zeros(0)
        v = scale(o, 1 / b0); w = jnp.zeros_like(v); b = 0.; del o
        for i in range(n):
            w, a = self.H(S, v, w, b); w, b = orth(w, v, a); b = float(b); al.append(float(a))
            if b < 1e-10 or i == n - 1: break
            be.append(b); v, w = scale(w, 1 / b), v
        return b0 ** 2, np.array(al), np.array(be)
    ckpt = None   # file for the bath parameters at the start of every iteration
    def solve(self, tc, mu, U, bath, nl=None):
        if self.ckpt:
            p, g = [], {K: [b[1:] for b in bath if b[0] == K] for K in range(3)}; [p.extend(x) for K in range(3) for x in g[K][::2]]; json.dump(dict(p=[float(x) for x in p], mu=float(mu)), open(self.ckpt + ".tmp", "w")); os.replace(self.ckpt + ".tmp", self.ckpt)
        L, no = ck.LAB, self.no; ek = np.diag(c.PH.T @ (tc - mu * np.eye(4)) @ c.PH); lab = np.concatenate([L, L, [L[b[0]] for b in bath]]); btw = lambda i, j: ((1 << max(i, j)) - 1) ^ ((1 << (min(i, j) + 1)) - 1)
        if self.lab is None: self.pc, _, self.ql, self.qh = ck.tables(no, lab); self.lab = lab
        assert (lab == self.lab).all(); self.U = U; e = np.concatenate([ek, -ek, [b[1] for b in bath]]); hop = [(K, 8 + l, a) for l, (K, _, a, _) in enumerate(bath) if a] + [(4 + K, 8 + l, b) for l, (K, _, _, b) in enumerate(bath) if b]
        two = [(i, j, 4 + k, 4 + l) for i in range(4) for j in range(i + 1, 4) for k in range(4) for l in range(k + 1, 4) if L[i] ^ L[j] ^ L[k] ^ L[l] == 0]
        self.masks = tuple(((1 << i) | (1 << j), btw(i, j)) for i, j, _ in hop), tuple(((1 << i) | (1 << j), (1 << k) | (1 << l), btw(i, j) ^ btw(k, l)) for i, j, k, l in two)
        s = np.arange(65536); tab = lambda e: tuple(jnp.asarray(sum((((s >> i) & 1) * x for i, x in enumerate(h)), np.zeros(65536)), RE) for h in (e[:16], e[16:])); t = np.array([x[2] for x in hop], float)
        self.one, self.zero = (*tab(e), jnp.asarray(t, RE)), (*tab(0 * e), jnp.asarray(0 * t, RE)); m = no // 2; nl = nl or (110 if no > 26 else 150)
        if self.S is None:   # total momentum of the ground state: small baths all four, large bath Q = 0 (as cdmft_k.py)
            es = [self.ground(self.sector(m, q), None)[0] for q in range(4)] if no <= 26 else [0, 1, 1, 1]; self.Q = int(np.argmin(es)); self.S = self.sector(m, self.Q); self.d0 = self.dim
        S = self.S; self.dim = self.d0; v0, self.v = self.v, None; E0, v, res, nst = self.ground(S, v0); del v0; occ = np.array(occupations(S[0], v)); n = 1 + (sum(occ[:4]) - sum(occ[4:])) / 4
        dbl = float(self.H(S, v, jnp.zeros_like(v), 0., True)[1]) / (4 * U) if U else 0.; cf = {}
        for K in (0, 1, 2):
            for sg, m2 in ((1, m + 1), (-1, m - 1)):
                S2 = self.sector(m2, self.Q ^ L[K])
                for nm, ops in (("1", (K,)), ("p", (K, 4 + K))) if K == 2 else (("1", (K,)),): cf[K, nm, sg] = self.cfrac(S2, create(tuple((o, sg > 0, 1.) for o in ops), S2[0], S, v), nl)
                del S2
        self.v = v; self.cf, self.E0, self.steps = cf, E0, nst; return dict(E0=E0, res=res, n=n, double=dbl)
    G = c.Impurity.G
def peak(): return jax.local_devices()[0].memory_stats()["peak_bytes_in_use"] / 1e9 if jax.default_backend() == "gpu" else float("nan")
if __name__ == "__main__" and sys.argv[1] in ("test", "speed"):
    rng = np.random.default_rng(0); tc = -np.array([[0, 1, 1, 0], [1, 0, 0, 1], [1, 0, 0, 1], [0, 1, 1, 0.]]) + .3 * np.fliplr(np.eye(4)); z = 1j * np.array([.1, .5, 2.]); nbk = int(sys.argv[2]) if len(sys.argv) > 2 else (2 if sys.argv[1] == "test" else 3)
    if sys.argv[1] == "test":
        for t in range(2):
            b = c.poles(rng.standard_normal(9 * nbk) * .6, nbk); A, B = ck.Impurity(8 * nbk), Impurity(8 * nbk); q = A.solve(tc, 1.7, 8., b, 150); r = B.solve(tc, 1.7, 8., b, 150); t0 = time.time(); r2 = B.solve(tc, 1.7, 8., b, 150)
            print(f"E0 {q['E0']:.9f} {r['E0']:.9f} {r2['E0']:.9f}  n {q['n']:.8f} {r2['n']:.8f}  double {q['double']:.8f} {r2['double']:.8f}  Green's function deviation {np.abs(A.G(z) - B.G(z)).max():.1e} (largest value {np.abs(A.G(z)).max():.2f})  Q {A.Q} {B.Q}  second solution {time.time() - t0:.1f} s", flush=True)
    else:
        B = Impurity(8 * nbk); B.Q = 0; b = c.poles(rng.standard_normal(9 * nbk) * .6, nbk); say = lambda what, t0: print(f"{what}: {time.time() - t0:.2f} s, peak memory {peak():.2f} GB", flush=True)
        def timed(S, v0):
            print(f"states {B.dim}, hops {len(B.masks[0])}, two-body {len(B.masks[1])}", flush=True); v = noisy(jnp.zeros(len(S[0]), RE), jax.random.PRNGKey(1), 1.); v = scale(v, 1 / norm(v)); w = jnp.zeros_like(v)
            for n in (1, 10):   # Lanczos steps including the vector operations
                t0 = time.time(); bb = 0.
                for i in range(n): w, a = B.H(S, v, w, bb); w, bb = orth(w, v, a); bb = float(bb); v, w = scale(w, 1 / bb), v
                say(f"{n} Lanczos steps", t0)
            del w; t0 = time.time(); S2 = B.sector(B.no // 2 + 1, B.Q ^ ck.LAB[0]); S2[0].block_until_ready(); say("neighbouring sector", t0)
            for n in (1, 2): t0 = time.time(); o = create(((0, True, 1.),), S2[0], S, v); float(norm(o)); say("creation operator", t0)
            t0 = time.time(); B.cfrac(S2, o, 10); say("10 Lanczos steps there", t0); sys.exit()
        B.ground = timed; B.solve(tc, 1.7, 8., b)
elif __name__ == "__main__":
    tp, tpp, x = map(float, sys.argv[1:4]); out = sys.argv[4]; U = float(sys.argv[5]) if len(sys.argv) > 5 else 8.; st = json.load(open(sys.argv[6])) if len(sys.argv) > 6 else None; e = os.environ.get; nbk = int(e("NBK", 3)); log = lambda s: print(s, flush=True)
    imp = Impurity(8 * nbk); imp.ckpt = out[:-5] + ".ckpt"
    if os.path.exists(imp.ckpt): st = json.load(open(imp.ckpt)); log("continued from " + os.path.basename(imp.ckpt))
    r, Sf, imp = c.run(tp, tpp, x, U, nbk, float(e("WC", 2.)), it=int(e("ITER", 25)), mix=float(e("MIX", .6)), start=st and ck.extend(st["p"], nbk), mu=st and st["mu"], log=log, imp=imp); mu = r["mu"]
    r["solution"] = dict(E0=float(imp.E0), cf=[[K, nm, sg, float(v[0]), np.asarray(v[1]).tolist(), np.asarray(v[2]).tolist()] for (K, nm, sg), v in imp.cf.items()])   # Lanczos coefficients: G and Sigma at any frequency without solving again (cdmft_rho.py)
    json.dump(r, open(out + ".part", "w"))
    r["Ds"] = {f"nk{nk}": c.stiffness(Sf, tp, tpp, mu, nk) for nk in (16, 32, 48)}; r["density"] = c.density(Sf, tp, tpp, mu, 32); s0 = Sf(1j * np.array([.02, .06])); r["Z_antinode"] = float(1 / (1 - s0[2, 0, 0, 0].imag / .02)); r["Sigma_an"] = float(s0[2, 0, 0, 1].real); r["gap_antinode"] = r["Z_antinode"] * r["Sigma_an"]
    json.dump(r, open(out, "w")); print("D_s", {k: round(float(v), 4) for k, v in r["Ds"].items()}, " rho = D_s / 4 =", round(float(r["Ds"]["nk48"]) / 4, 4), " n, <cc>", np.round(r["density"], 4), " Z", round(r["Z_antinode"], 3), "gap", round(r["gap_antinode"], 4), f" peak memory {peak():.2f} GB")
