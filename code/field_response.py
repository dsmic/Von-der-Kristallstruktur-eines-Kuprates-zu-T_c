"""Response parameters of a canonical VAFQMC state (--mf) to a uniform vector potential, without training under the field (periodic boundary, clusters without a sign change of h).
At A = 0 the state is real, so the energy with extra parameters g that are odd in A is quadratic: E(A, g) = E0 + 1/2 K A^2 + A b.g + 1/2 g.H.g with
  K = <d2h/dA2>,  b_i = d<J>/dg_i,  H_ij = d2E/dg_i dg_j   (all from samples at A = 0, J = dh/dA),
  rho = [K - b.H^-1.b] / 4N  for the best response;  rigid state: K / 4N;  the usual rho_a (state follows the Peierls phase, g = A) is [K + b.g_P] / 4N.
Directions g (x-odd, imaginary, translation invariant):
  T<j>:<op>  current-type term D_op in the kinetic exponent of step j (0 ... n): nn sin kx, dg sin kx cos ky, k2 sin kx cos 2ky, sd = dg with sign (spin x sublattice)
  phi        first-order change of phi_MF under the Peierls phase (vafqmc_mf.dA_parts)
  F<l>:<d>   phase i g sum_i x_l,i (x_l+1,i+d - x_l+1,i-d) of the auxiliary fields of neighbouring layers, d = nn (1,0), dg (1,1) + (1,-1)
Estimates: g from one half of the samples, energy from the other half (no gain from noise), jackknife over blocks. Matrices are written to out.npz.
Usage: python field_response.py Lx Ly Nup Ndn U tp tpp n tau state.pkl out.npz [batches] [chains]"""
import sys, os, pickle, time
os.environ["VAFQMC_QR"] = "0"
import numpy as np
import jax, jax.numpy as jnp
jax.config.update("jax_enable_x64", True)
from vafqmc import hopping, propagate
from vafqmc_mf import make_builder
from vafqmc_ising import make_sweep
from vafqmc_rho import hop_derivs
Lx, Ly, Nu, Nd = map(int, sys.argv[1:5]); U, tp, tpp = map(float, sys.argv[5:8]); n = int(sys.argv[8]); tau = float(sys.argv[9]); fin, fout = sys.argv[10:12]
nb = int(sys.argv[12]) if len(sys.argv) > 12 else 200; nc = int(sys.argv[13]) if len(sys.argv) > 13 else 256; N = Lx * Ly; t0 = time.time()
_, build = make_builder(Lx, Ly, Nu, Nd, U, n, tau, tp, tpp)
th = {k: jnp.asarray(v, dtype=jnp.float64) for k, v in pickle.load(open(fin, "rb")).items()}
h0, dh, d2h = map(jnp.asarray, hop_derivs(Lx, Ly, tp, tpp)); p0 = build(th); dA = build.dA(th, "x"); ts = np.asarray(jnp.concatenate([jnp.zeros(1), tau * jax.nn.softmax(th["w"])])); ts = np.concatenate([(ts[1:] + ts[:-1]) / 2, ts[-1:] / 2])
x_, y_ = np.arange(N) % Lx, np.arange(N) // Lx; site = lambda x, y: x % Lx + Lx * (y % Ly); stag = (-1.) ** (x_ + y_)
def cur(ds):   # i sum_d (|i+d><i| - h.c.), purely imaginary Hermitian
    M = np.zeros((N, N))
    for d in ds: M[site(x_ + d[0], y_ + d[1]), np.arange(N)] += 1; M[np.arange(N), site(x_ + d[0], y_ + d[1])] -= 1
    return M
O = {"nn": cur([(1, 0)]), "dg": cur([(1, 1), (1, -1)]), "k2": cur([(1, 2)] if Ly == 4 else [(1, 2), (1, -2)])}; O = {k: np.stack([v, v]) for k, v in O.items()}
O["sd"] = np.stack([O["dg"][0] * stag[None], -O["dg"][0] * stag[None]])   # dg connects sites of one sublattice: still Hermitian
names, dT, dphu, dphd, dF = [], [], [], [], []; z = lambda: (np.zeros((n + 1, 2, N, N)), np.zeros((N, Nu)), np.zeros((N, Nd)), np.zeros((max(n - 1, 1), 2)))
def add(nm, T=None, ph=None, F=None):
    a = z(); names.append(nm); dT.append(a[0] if T is None else T); dphu.append(a[1] if ph is None else ph[0]); dphd.append(a[2] if ph is None else ph[1]); dF.append(a[3] if F is None else F)
for j in range(n + 1):
    for k, v in O.items(): T = z()[0]; T[j] = ts[j] * v; add(f"T{j}:{k}", T=T)
im = lambda t: np.asarray(jnp.imag(t)); assert max(abs(np.real(np.asarray(dA[k]))).max() for k in dA) < 1e-12
if abs(im(dA["phi_up"])).max() > 1e-8: add("phi", ph=(im(dA["phi_up"]), im(dA["phi_dn"])))
for l in range(n - 1):
    for q in range(2): F = z()[3]; F[l, q] = 1; add(f"F{l}:{('nn', 'dg')[q]}", F=F)
P = len(names); dT, dphu, dphd, dF = map(lambda t: jnp.asarray(np.stack(t)), (dT, dphu, dphd, dF))
gP = np.zeros(P); Tfull = im(dA["T"]); B = np.asarray(dT).reshape(P, -1); gP = np.linalg.lstsq(B.T, Tfull.reshape(-1), rcond=None)[0]; assert abs(B.T @ gP - Tfull.reshape(-1)).max() < 1e-9   # Peierls direction in this basis
if "phi" in names: gP[names.index("phi")] = 1.
nbr = [site(x_ + 1, y_), site(x_ - 1, y_)], [(site(x_ + 1, y_ + 1), site(x_ - 1, y_ + 1)), (site(x_ + 1, y_ - 1), site(x_ - 1, y_ - 1))]
def ffun(x):   # (n-1, 2) field correlations, odd under x reflection
    if n < 2: return jnp.zeros((1, 2))
    a, b = x[:-1], x[1:]; return jnp.stack([jnp.sum(a * (b[:, nbr[0][0]] - b[:, nbr[0][1]]), -1), sum(jnp.sum(a * (b[:, r] - b[:, l]), -1) for r, l in nbr[1])], -1)
Hc = (h0 + 0j, dh + 0j, d2h + 0j)
def params(g): return {"T": p0["T"], "Ti": jnp.tensordot(g, dT, 1), "a": p0["a"], "phi_up": p0["phi_up"], "phi_up_i": jnp.tensordot(g, dphu, 1), "phi_dn": p0["phi_dn"], "phi_dn_i": jnp.tensordot(g, dphd, 1)}
def loc(g, xx):   # log weight, local energy, current, diamagnetic term
    p = params(g); Rk = propagate(p, xx[1]); Lb = propagate(p, xx[0]); ell = 0.; Ms = []
    for (R, lr, _), (L, ll, _) in zip(Rk, Lb):
        Lh = L.conj().T; Q = Lh @ R; sg, ld = jnp.linalg.slogdet(Q); ell = ell + ld + jnp.log(sg); Ms.append(R @ jnp.linalg.solve(Q, Lh))
    f = jnp.sum(jnp.tensordot(g, dF, 1) * (ffun(xx[1]) - ffun(xx[0])))
    ex = lambda h: jnp.sum(h * Ms[0].T) + jnp.sum(h * Ms[1].T)
    return ell + 1j * f, ex(Hc[0]) + U * jnp.sum(jnp.diagonal(Ms[0]) * jnp.diagonal(Ms[1])), ex(Hc[1]), ex(Hc[2])
g0 = jnp.zeros(P); vl = jax.vmap(loc, (None, 0))
@jax.jit
def measure(xs, Er, W=1.):   # W: weights of the configurations (test_field_response.py: full enumeration)
    l, e, J, d = vl(g0, xs); s = W * jnp.exp(1j * jnp.imag(l)); s0 = jnp.real(s)
    dl, de, dJ, _ = jax.jacfwd(vl)(g0, xs)                                # (chains, P) complex
    b = jnp.mean(jnp.real(s[:, None] * (dl * J[:, None] + dJ)), 0); c = e - Er
    def two(g): l, e, _, _ = vl(g, xs); return jnp.stack([jnp.mean(jnp.real(s * (c * l + e))), jnp.mean(jnp.real(s * l))])
    H2 = jax.jacfwd(jax.jacrev(two))(g0)
    ot = lambda w, a, b: jnp.real(jnp.einsum("c,ci,cj->ij", w, a, b)) / xs.shape[0]
    x = ot(s, dl, de); Hm = H2[0] + ot(s * c, dl, dl) + x + x.T; Qm = H2[1] + ot(s, dl, dl)
    return dict(s=jnp.mean(s0), E=jnp.mean(jnp.real(s * e)), K=jnp.mean(jnp.real(s * d)), b=b, H=Hm, Q=Qm)
sw = make_sweep(); key = jax.random.PRNGKey(7); key, k = jax.random.split(key); xs = jnp.where(jax.random.bernoulli(k, .5, (nc, 2, n, N)), 1., -1.)
for _ in range(100): key, k = jax.random.split(key); xs, acc = sw(k, p0, xs)
Er = None; R = []
for i in range(nb):
    for _ in range(2): key, k = jax.random.split(key); xs, acc = sw(k, p0, xs)
    if Er is None: l, e, _, _ = vl(g0, xs); s = jnp.cos(jnp.imag(l)); Er = float(jnp.sum(s * jnp.real(e)) / jnp.sum(s))
    R.append(jax.tree_util.tree_map(np.asarray, measure(xs, Er)))
    if i in (0, 4, nb // 2): print(f"batch {i} ({time.time() - t0:.0f} s)", flush=True)
D = {k: np.stack([r[k] for r in R]) for k in R[0]}; np.savez(fout, names=np.array(names), gP=gP, Er=Er, N=N, **D)
print(f"{P} directions, {nb * nc} samples, acc {float(acc):.2f} ({time.time() - t0:.0f} s)"); os.system(f"{sys.executable} {os.path.join(os.path.dirname(os.path.abspath(__file__)), 'field_response_ana.py')} {fout}")
