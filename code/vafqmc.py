"""Shared building blocks of the VAFQMC code (hopping with APBC/twist, propagate, cholqr, pair_spec, stats, init_params) and the
original continuous-HS / HMC version (described below, mostly historical; production runs use vafqmc_ising + vafqmc_mf or
vafqmc_nambu through vafqmc_par.py).

VAFQMC for the 2D Hubbard model (JAX), after Sorella (arXiv:2101.07045) and the structure of
hafqmc (Chen, Zhang, E, Car; github.com/y1xiaoc/hafqmc, Apache-2.0). Own implementation for the lattice.

Ansatz (per spin s = +1 up, -1 down), continuous Gaussian HS fields x_l (one per site and layer):
    U_s(x) = E_L^s D_L^s(x_L) ... E_1^s D_1^s(x_1) E_0^s,   E_l^s = expm(-T_l^s),   D_l^s = diag(exp(s a_l * x_l))
    |psi> = int dx N(x) U(x) |phi0>
from exp(-dtau U n_up n_dn) = exp(-dtau U n/2) int dx N(x) exp(x sqrt(dtau U) (n_up - n_dn)) (constant factor dropped at fixed N).
T_l^s (symmetric), a_l (per site), phi0^s are variational. Energy with bra fields x' and ket fields x:
    E = <s E_L>_{|w|} / <s>_{|w|},  w = N(x) N(x') prod_s det(L_s^T R_s),  R_s = U_s(x) phi0_s, L_s = U_s(x') phi0_s,
    M_s = R_s (L_s^T R_s)^-1 L_s^T,  <c+_i c_j>_mixed = M_s[j, i],
    E_L = sum_s tr(h M_s) + U sum_i M_up[i,i] M_dn[i,i]   (exact Wick, spin-decoupled determinants).
Sampling: HMC on (x, x') with target N(x)N(x') g, guide g = sqrt(O^2 + eps^2 B^2), O = prod_s det(L_s^T R_s),
B = prod_s sqrt(det(L_s^T L_s) det(R_s^T R_s)) (Cauchy-Schwarz bound, |O| <= B). eps = 0 is |w| sampling (as hafqmc), which
cannot cross nodes of O (chains trapped in sign domains) and gives E_L ~ 1/O tails of infinite variance; eps > 0 removes both
(weights O/g bounded, O E_L finite). Estimator E = sum (O/g) E_L / sum (O/g). Gradient: reweighting with rel_w = exp(logw(theta) - logw_sampled),
differentiated through E_L and rel_w (hafqmc calc_statistics). float64 throughout.
"""
import argparse, json, time, pickle, os
QR = int(os.environ.get("VAFQMC_QR", "0"))   # k > 0: CholeskyQR of the Slater matrix every k layers (float32 at tau >~ 1); 0: off
import numpy as np
import jax, jax.numpy as jnp
from jax import lax
jax.config.update("jax_enable_x64", True)
import optax


def hopping(Lx, Ly, tp=0.0, tpp=0.0, t=1.0, apbcx=False, A=0.0, deriv=False, apbcy=False, Ay=0.0, ddir="x"):
    """h_ij for H_kin = sum h_ij c+_i c_j, PBC (apbcx: antiperiodic in x = flux pi). Site index i = x + Lx*y.
    Peierls twist A per unit x-displacement: the term c+_j c_i (i -> j, displacement dx) gets exp(i A dx).
    deriv=True returns dh/dA (current operator J = dH/dA). Real array if A == 0 and not deriv."""
    N = Lx * Ly
    cplx = (A != 0.0) or (Ay != 0.0) or deriv   # Ay: Peierls twist per unit y-displacement; ddir: direction of d/dA for deriv
    h = np.zeros((N, N), complex if cplx else float)
    def idx(x, y): return (x % Lx) + Lx * (y % Ly)
    for y in range(Ly):
        for x in range(Lx):
            i = idx(x, y)
            for (dx, dy, amp) in [(1, 0, -t), (0, 1, -t), (1, 1, -tp), (1, -1, -tp), (2, 0, -tpp), (0, 2, -tpp)]:
                if amp == 0.0: continue
                j = idx(x + dx, y + dy)
                ph = ((-1.0) ** ((x + dx) // Lx) if apbcx else 1.0) * ((-1.0) ** ((y + dy) // Ly) if apbcy else 1.0)
                if cplx:
                    v = amp * ph * np.exp(1j * (A * dx + Ay * dy)) * ((1j * (dx if ddir == "x" else dy)) if deriv else 1.0)
                    h[j, i] += v; h[i, j] += np.conj(v)   # Hermitian; also for dh/dA since conj(i dx z) = -i dx conj(z)
                else:
                    h[i, j] += amp * ph; h[j, i] += amp * ph
    return h


def init_params(h, Nup, Ndn, U, L, tau, af=0.0, seed=0, noise=1e-3, Lx=None):
    """phi0: lowest orbitals of h + staggered field af (opposite for the spins); T_l = dtau*h (half steps at the ends)."""
    N = h.shape[0]
    Lx = Lx or int(round(np.sqrt(N)))
    rng = np.random.default_rng(seed)
    stag = np.array([(-1) ** (i % Lx + i // Lx) for i in range(N)], float)
    phis = []
    for s, n in ((1, Nup), (-1, Ndn)):
        e, v = np.linalg.eigh(h + s * af * np.diag(stag) + noise * np.diag(rng.standard_normal(N)))
        phis.append(v[:, :n])
    dtau = tau / L
    T = np.stack([np.stack([h * dtau * (0.5 if l in (0, L) else 1.0)] * 2) for l in range(L + 1)])  # (L+1, 2, N, N)
    a = np.full((L, N), np.sqrt(dtau * U))
    p = {"phi_up": jnp.array(phis[0].real), "phi_dn": jnp.array(phis[1].real), "T": jnp.array(T.real), "a": jnp.array(a)}
    if np.iscomplexobj(h):   # twist: imaginary parts as separate real parameters (T = Tr + i Ti Hermitian, phi complex)
        p.update(phi_up_i=jnp.array(phis[0].imag), phi_dn_i=jnp.array(phis[1].imag), Ti=jnp.array(T.imag))
    return p


def get_T(params):
    """Hermitian T (real symmetric without twist)."""
    T = 0.5 * (params["T"] + jnp.swapaxes(params["T"], -1, -2))
    if "Ti" in params:
        T = T + 0.5j * (params["Ti"] - jnp.swapaxes(params["Ti"], -1, -2))
    return T


def get_phis(params):
    if "phi_up_i" in params:
        return params["phi_up"] + 1j * params["phi_up_i"], params["phi_dn"] + 1j * params["phi_dn_i"]
    return params["phi_up"], params["phi_dn"]


def cholqr(R):
    """CholeskyQR2: R = Q C (Q orthonormal columns, C upper triangular with positive diagonal); matmul + small
    Cholesky only (batched QR is very slow on GPUs). Returns Q, log det C (real; det C > 0)."""
    def one(R):
        c = jnp.linalg.cholesky(R.conj().T @ R)                       # lower, R^+R = c c^+
        Q = jax.scipy.linalg.solve_triangular(c, R.conj().T, lower=True).conj().T
        return Q, jnp.sum(jnp.log(jnp.real(jnp.diagonal(c))))
    Q1, l1 = one(R); Q2, l2 = one(Q1)
    return Q2, l1 + l2


FIELD_NB = None   # neighbour lists of the field coupling K (--jfield): list over shells of (N, z) site indices, set by set_field_nb


def set_field_nb(Lx, Ly, shells):
    """Shells of the field coupling: 1: nearest neighbours, 2: + diagonal neighbours (periodic)."""
    global FIELD_NB
    x, y = np.arange(Lx * Ly) % Lx, np.arange(Lx * Ly) // Lx
    D = [((1, 0), (-1, 0), (0, 1), (0, -1)), ((1, 1), (1, -1), (-1, 1), (-1, -1))][:shells]
    FIELD_NB = [np.stack([(x + dx) % Lx + Lx * ((y + dy) % Ly) for dx, dy in d], 1) for d in D]


def field_lw(params, x):
    """log of the positive weight p(x) = exp(sum_m sum_l K[m, l] sum_<ij>_m x_li x_lj) of the Ising fields x (n, N): Psi = sum_x p(x) U(x)|phi>
    (correlated fields; still one wave function, so everything stays variational). 0 without K."""
    if "K" not in params: return 0.0
    return sum(jnp.sum(params["K"][m] * 0.5 * jnp.sum(x * x[:, nb].sum(-1), -1)) for m, nb in enumerate(FIELD_NB))


def field_flip(K, zk, i):
    """Metropolis factor p(x')/p(x) for flipping site i of one layer zk (N,); K: (shells,) of this layer."""
    return jnp.exp(-2.0 * zk[i] * sum(K[m] * jnp.sum(zk[jnp.asarray(nb)[i]]) for m, nb in enumerate(FIELD_NB)))


def propagate(params, x):
    """x: (L, N) fields -> [(R_s, logabs_s, phase_s)] with U_s(x) phi0_s = R_s * C_s, log|det C_s| = logabs_s, phase(det C_s) = phase_s.
    Without QR: C = 1. With QR (VAFQMC_QR=1): R_s orthonormal columns; the Green's function R (L^+R)^-1 L^+ is unchanged."""
    E = jax.vmap(jax.vmap(jax.scipy.linalg.expm))(-get_T(params))  # (L+1, 2, N, N), Hermitian
    a = params["a"]
    Ls = a.shape[0]
    out = []
    for si, (s, phi) in enumerate(zip((1.0, -1.0), get_phis(params))):
        R = E[0, si] @ phi
        if not QR:
            def body(R, inp):
                El, al, xl = inp
                return El @ (jnp.exp(s * al * xl)[:, None] * R), None
            R, _ = lax.scan(body, R, (E[1:, si], a, x))
            out.append((R, 0.0, 1.0))
        else:
            k = QR if Ls % QR == 0 else 1          # groups of k layers, CholeskyQR after each group
            def inner(R, inp):
                El, al, xl = inp
                return El @ (jnp.exp(s * al * xl)[:, None] * R), None
            def body(c, inp):
                R, la = c
                R, _ = lax.scan(inner, R, inp)
                Q, l = cholqr(R)
                return (Q, la + l), None
            grp = lambda t: t.reshape(Ls // k, k, *t.shape[1:])
            Q, l0 = cholqr(R)
            (R, la), _ = lax.scan(body, (Q, l0), (grp(E[1:, si]), grp(a), grp(x)))
            out.append((R, la, 1.0))   # det C > 0: no phase
    if "K" in params: R, la, ph = out[0]; out[0] = (R, la + field_lw(params, x), ph)
    return out


def make_funcs(h, U, eps=0.0, dh=None):
    h = jnp.array(h)
    dh = None if dh is None else jnp.array(dh)

    def logw_and_parts(params, xx):
        """xx: (2, L, N) = (bra x', ket x). Returns sign, log|w| (overlap only), M_up, M_dn."""
        Rk = propagate(params, xx[1])
        Lb = propagate(params, xx[0])
        sign, logw, Ms = 1.0, 0.0, []
        for (R, lr, pr), (Lm, ll, pl) in zip(Rk, Lb):
            Lh = Lm.conj().T
            O = Lh @ R
            sg, ld = jnp.linalg.slogdet(O)   # sg: sign, or complex phase with twist
            sign = sign * sg * pr * jnp.conj(pl); logw = logw + ld + lr + ll
            Ms.append(R @ jnp.linalg.solve(O, Lh))
        return sign, logw, Ms



    def jloc_fn(params, xx):   # local current <dH/dA> (mixed estimator), with sign/phase and log|w|
        sign, logw, (Mu, Md) = logw_and_parts(params, xx)
        return jnp.sum(dh * Mu.T) + jnp.sum(dh * Md.T), sign, logw

    def eloc_fn(params, xx):
        sign, logw, (Mu, Md) = logw_and_parts(params, xx)
        ekin = jnp.sum(h * Mu.T) + jnp.sum(h * Md.T)   # tr(h M) = sum_ij h_ij M_ji
        epot = U * jnp.sum(jnp.diag(Mu) * jnp.diag(Md))
        return ekin + epot, sign, logw

    def logdens(params, xx):  # target for sampling: N(x)N(x')|w|
        Rk = propagate(params, xx[1]); Lb = propagate(params, xx[0])
        logw = sum(jnp.linalg.slogdet(Lm.conj().T @ R)[1] + lr + ll for (R, lr, _), (Lm, ll, _) in zip(Rk, Lb))
        if eps > 0:   # log g, g = sqrt(O^2 + eps^2 B^2)
            logB = sum(0.5 * (jnp.linalg.slogdet(Lm.conj().T @ Lm)[1] + jnp.linalg.slogdet(R.conj().T @ R)[1]) + lr + ll
                       for (R, lr, _), (Lm, ll, _) in zip(Rk, Lb))
            logw = 0.5 * jnp.logaddexp(2 * logw, 2 * (jnp.log(eps) + logB))
        return logw - 0.5 * jnp.sum(xx ** 2)

    def logcos(params, xx):  # log(|O|/B)
        Rk = propagate(params, xx[1]); Lb = propagate(params, xx[0])
        return sum(jnp.linalg.slogdet(Lm.conj().T @ R)[1] - 0.5 * (jnp.linalg.slogdet(Lm.conj().T @ Lm)[1] + jnp.linalg.slogdet(R.conj().T @ R)[1])
                   for (R, _, _), (Lm, _, _) in zip(Rk, Lb))

    def corr_fn(params, xx, F):
        """Mixed estimators (Wick) per sample: [N(q), S(q), n_i, Sz_i] (4N); F_qi = exp(i q r_i). <c+_i c_j> = M_ji.
        N(q) = 1/N sum_ij e^{iq(ri-rj)} <n_i n_j>, S(q) the same for Sz. Same spin: <n_i n_j> = M_ii M_jj + M_ji (d_ij - M_ij)."""
        sign, logw, (Mu, Md) = logw_and_parts(params, xx)
        n = Mu.shape[0]; I = jnp.eye(n, dtype=Mu.dtype)
        du, dd = jnp.diag(Mu), jnp.diag(Md)
        Fc = jnp.conj(F)
        ex = sum(jnp.sum((F @ (M.T * (I - M))) * Fc, axis=1) for M in (Mu, Md))   # exchange parts, both spins
        dn, sz = du + dd, 0.5 * (du - dd)
        Nq = ((F @ dn) * (Fc @ dn) + ex) / n
        Sq = ((F @ sz) * (Fc @ sz) + 0.25 * ex) / n
        return jnp.concatenate([Nq, Sq, dn, sz]), sign, logw

    def h2_fn(params, xx):
        """Mixed <L|H^2|R>/<L|R> by Wick, per spin G = M with <c+_i c_j> = G_ji, Gb = 1 - G:
        <A B> = tr(aG) tr(bG) + tr(a Gb b G) for one-body A, B; spins factorise for fixed fields.
        H = K_up + K_dn + U sum_i n_iu n_id. Returns (E_L, H2_L, sign, log|w|)."""
        sign, logw, Ms = logw_and_parts(params, xx)
        n = Ms[0].shape[0]; I = jnp.eye(n, dtype=Ms[0].dtype)
        k, d, KK, KV, P = [], [], [], [], []
        for G in Ms:
            Gb = I - G
            ks = jnp.trace(h @ G); k.append(ks); ds = jnp.diag(G); d.append(ds)
            KK.append(ks ** 2 + jnp.trace(h @ Gb @ h @ G))                    # <K_s K_s>
            KV.append(2 * ks * ds + jnp.diag(G @ h @ Gb) + jnp.diag(Gb @ h @ G))   # <K_s n_i> + <n_i K_s>
            P.append(jnp.outer(ds, ds) + Gb * G.T)                            # <n_i n_j>_s
        e = k[0] + k[1] + U * jnp.sum(d[0] * d[1])
        h2 = KK[0] + KK[1] + 2 * k[0] * k[1] + U * (jnp.sum(KV[0] * d[1]) + jnp.sum(KV[1] * d[0])) + U ** 2 * jnp.sum(P[0] * P[1])
        return e, h2, sign, logw

    def pair_fn(params, xx, spec):
        """d-wave pair correlations P_d(r) = (1/N) sum_i <D+_i D_{i+r}> (mixed estimator), D+_i = 1/2 sum_delta s_delta w b+_{i,i+delta},
        b+_ij = (c+_iu c+_jd - c+_id c+_ju)/sqrt2 (as nqs_sbp.py; boundary gauge: w = APBC sign of the bond).
        Spins factorise for fixed fields: <b+_ij b_kl> = 1/2 [gu(i,k)gd(j,l) + gu(i,l)gd(j,k) + gu(j,k)gd(i,l) + gu(j,l)gd(i,k)],
        g(a,c) = <c+_a c_c> = M[c,a]. spec = (I, J, W, Mi): I (N,), J/W (4,N) bond partners/weights*s_delta, Mi (R,N) i+r."""
        sign, logw, (Mu, Md) = logw_and_parts(params, xx)
        gu, gd = Mu.T, Md.T
        I, J, W, Mi = spec
        def one(m):                     # m: (N,) site i + r
            Jm = J[:, m]; Wm = W[:, m]  # partners of m: (4, N)
            tot = 0.0
            for a in range(4):
                j = J[a]; wa = W[a]
                for b in range(4):
                    l = Jm[b]; wb = Wm[b]
                    t = gu[I, m] * gd[j, l] + gu[I, l] * gd[j, m] + gu[j, m] * gd[I, l] + gu[j, l] * gd[I, m]
                    tot = tot + jnp.sum(0.5 * wa * jnp.conj(wb) * t)
            return 0.25 * tot / I.shape[0]
        return jax.vmap(one)(Mi), sign, logw

    eloc_fn.jloc = jloc_fn
    eloc_fn.corr = corr_fn
    eloc_fn.pair = pair_fn
    eloc_fn.h2 = h2_fn
    return eloc_fn, logdens, logcos


def make_hmc(logdens, dt, nleap):
    vg = jax.value_and_grad(logdens, argnums=1)

    def one_chain(key, params, q, ld, g):
        k1, k2 = jax.random.split(key)
        p = jax.random.normal(k1, q.shape)
        H0 = -ld + 0.5 * jnp.sum(p ** 2)
        def step(c, _):
            q, p, g = c
            p = p + 0.5 * dt * g
            q = q + dt * p
            ld, g = vg(params, q)
            p = p + 0.5 * dt * g
            return (q, p, g), ld
        (q2, p2, g2), lds = lax.scan(step, (q, p, g), None, length=nleap)
        ld2 = lds[-1]
        H1 = -ld2 + 0.5 * jnp.sum(p2 ** 2)
        acc = jnp.log(jax.random.uniform(k2)) < (H0 - H1)
        acc = acc & jnp.isfinite(ld2)
        return (jnp.where(acc, q2, q), jnp.where(acc, ld2, ld), jnp.where(acc, g2, g)), acc

    @jax.jit
    def sweep(key, params, q, ld, g):
        keys = jax.random.split(key, q.shape[0])
        (q, ld, g), acc = jax.vmap(one_chain, in_axes=(0, None, 0, 0, 0))(keys, params, q, ld, g)
        return q, ld, g, acc.mean()

    @jax.jit
    def refresh(params, q):
        ld, g = jax.vmap(vg, in_axes=(None, 0))(params, q)
        return ld, g

    return sweep, refresh


def make_loss(eloc_fn, chunk):
    def loss(params, xs, logw_s):
        """xs: (n, 2, L, N); logw_s: log|w| at sampling (stop-grad). Reweighted energy (differentiable)."""
        n = xs.shape[0]
        xs_c = xs.reshape(n // chunk, chunk, *xs.shape[1:])
        f = jax.checkpoint(jax.vmap(eloc_fn, in_axes=(None, 0)), prevent_cse=False)
        el, sg, lw = lax.map(lambda xc: f(params, xc), xs_c)
        el, sg, lw = el.reshape(-1), sg.reshape(-1), lw.reshape(-1)
        d = lw - lax.stop_gradient(logw_s)
        rw = jnp.exp(d)   # = |O|/g_sampled <= 1 (eps>0); = 1 at sampling params (eps=0)
        es = jnp.mean(jnp.real(el * sg) * rw); s = jnp.mean(jnp.real(sg) * rw)   # Re: phase with twist
        return es / s, (el, sg, rw)
    return loss


def stats(el, sg, nblk=16):
    """sg: signed weights (sign or complex phase, times |O|/g). E = sum Re(el sg) / sum Re(sg), jackknife over nblk blocks."""
    n = len(el) // nblk * nblk
    el, sg = np.asarray(el[:n]), np.asarray(sg[:n])
    es, s = np.real(el * sg), np.real(sg)
    E = es.sum() / s.sum()
    es_b = es.reshape(nblk, -1).sum(1); s_b = s.reshape(nblk, -1).sum(1)
    jk = np.array([(es_b.sum() - es_b[k]) / (s_b.sum() - s_b[k]) for k in range(nblk)])
    err = np.sqrt((nblk - 1) * np.mean((jk - jk.mean()) ** 2))
    return E, err, np.mean(s)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("Lx", type=int); ap.add_argument("Ly", type=int)
    ap.add_argument("Nup", type=int); ap.add_argument("Ndn", type=int); ap.add_argument("U", type=float)
    ap.add_argument("tag")
    ap.add_argument("--tp", type=float, default=0.0); ap.add_argument("--tpp", type=float, default=0.0)
    ap.add_argument("--apbcx", action="store_true")
    ap.add_argument("--L", type=int, default=4); ap.add_argument("--tau", type=float, default=1.0)
    ap.add_argument("--af", type=float, default=0.0)
    ap.add_argument("--chains", type=int, default=512); ap.add_argument("--sweeps", type=int, default=2)
    ap.add_argument("--dt", type=float, default=0.1); ap.add_argument("--nleap", type=int, default=10)
    ap.add_argument("--iters", type=int, default=500); ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--burn", type=int, default=50); ap.add_argument("--chunk", type=int, default=64)
    ap.add_argument("--every", type=int, default=10); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--neval", type=int, default=0, help="final evaluation: number of sweeps x chains samples")
    ap.add_argument("--init", default=None)
    ap.add_argument("--eps", type=float, default=0.0, help="guide regularisation (0 = |w| sampling, <0: relative to median |O|/B)")
    a = ap.parse_args()

    h = hopping(a.Lx, a.Ly, a.tp, a.tpp, apbcx=a.apbcx)
    N = a.Lx * a.Ly
    params = init_params(h, a.Nup, a.Ndn, a.U, a.L, a.tau, a.af, a.seed, Lx=a.Lx)
    if a.init:
        params = jax.tree_util.tree_map(jnp.array, pickle.load(open(a.init, "rb")))
    key = jax.random.PRNGKey(a.seed)
    key, k = jax.random.split(key)
    q = jax.random.normal(k, (a.chains, 2, a.L, N))
    eps = a.eps
    if eps < 0:  # relative: eps = |eps| * median(|O|/B) after a short |w|-sampled burn-in
        eloc_fn, logdens, logcos = make_funcs(h, a.U, 0.0)
        sweep, refresh = make_hmc(logdens, a.dt, a.nleap)
        ld, g = refresh(params, q)
        for b in range(20):
            key, k = jax.random.split(key); q, ld, g, acc = sweep(k, params, q, ld, g)
        lc = np.asarray(jax.jit(jax.vmap(logcos, in_axes=(None, 0)))(params, q))
        eps = -eps * float(np.exp(np.median(lc)))
        print(f"auto eps: median |O|/B = {np.exp(np.median(lc)):.3e} -> eps = {eps:.3e}", flush=True)
    eloc_fn, logdens, logcos = make_funcs(h, a.U, eps)
    sweep, refresh = make_hmc(logdens, a.dt, a.nleap)
    loss = make_loss(eloc_fn, min(a.chunk, a.chains))
    vg_loss = jax.jit(jax.value_and_grad(loss, has_aux=True))
    opt = optax.adam(a.lr)
    ost = opt.init(params)
    ld, g = refresh(params, q)
    print(f"VAFQMC {a.Lx}x{a.Ly} {a.Nup}+{a.Ndn} U={a.U} tp={a.tp} tpp={a.tpp} L={a.L} tau={a.tau} eps={a.eps} "
          f"params={sum(x.size for x in jax.tree_util.tree_leaves(params))}", flush=True)
    t0 = time.time()
    for b in range(a.burn):
        key, k = jax.random.split(key); q, ld, g, acc = sweep(k, params, q, ld, g)
    print(f"burn-in {a.burn} sweeps, acc {float(acc):.2f}, {time.time()-t0:.1f}s", flush=True)
    hist = []
    for it in range(1, a.iters + 1):
        for _ in range(a.sweeps):
            key, k = jax.random.split(key); q, ld, g, acc = sweep(k, params, q, ld, g)
        logw_s = ld + 0.5 * jnp.sum(q ** 2, axis=(1, 2, 3))
        (E, (el, sg, rw)), grads = vg_loss(params, q, logw_s)
        upd, ost = opt.update(grads, ost, params)
        params = optax.apply_updates(params, upd)
        ld, g = refresh(params, q)
        if it % a.every == 0 or it == 1:
            Em, err, s = stats(el, sg * rw)
            hist.append((it, Em, err, s, float(acc)))
            print(f"it {it}: E={Em:.5f} +- {err:.5f}  E/N={Em/N:.5f}  <s>={s:.3f}  acc={float(acc):.2f} ({time.time()-t0:.0f}s)", flush=True)
    pickle.dump(jax.tree_util.tree_map(np.asarray, params), open(a.tag + ".pkl", "wb"))
    res = {"Lx": a.Lx, "Ly": a.Ly, "Nup": a.Nup, "Ndn": a.Ndn, "U": a.U, "tp": a.tp, "tpp": a.tpp, "L": a.L, "tau": a.tau,
           "iters": a.iters, "chains": a.chains, "lr": a.lr, "hist": hist}
    if a.neval:
        els, sgs = [], []
        for _ in range(a.neval):
            for _ in range(a.sweeps):
                key, k = jax.random.split(key); q, ld, g, acc = sweep(k, params, q, ld, g)
            logw_s = ld + 0.5 * jnp.sum(q ** 2, axis=(1, 2, 3))
            _, (el, sg, rw) = loss(params, q, logw_s)
            els.append(np.asarray(el)); sgs.append(np.asarray(sg * rw))
        # blocks over chain groups (not over rounds): captures chains trapped in sign domains
        el, sg = np.stack(els).T.reshape(-1), np.stack(sgs).T.reshape(-1)
        np.savez(a.tag + "_samples.npz", el=np.stack(els), sg=np.stack(sgs))
        E, err, s = stats(el, sg, nblk=32)
        cs = np.sign(np.stack(sgs)).mean(0)
        print(f"per-chain sign: frac |mean|=1: {np.mean(np.abs(cs) == 1):.3f}, frac chains mean<0: {np.mean(cs < 0):.3f}", flush=True)
        res.update(E=E, dE=err, sign=s, nsamp=len(el))
        print(f"final: E={E:.5f} +- {err:.5f}  E/N={E/N:.6f}  <s>={s:.3f}  ({len(el)} samples)", flush=True)
    json.dump(res, open(a.tag + ".json", "w"))


if __name__ == "__main__":
    main()


def pair_spec(Lx, Ly, disps, apbcx=False, apbcy=False, wind=(0, 0)):
    """index arrays for eloc_fn.pair: I (N,), J/W (4,N) = nn partner / s_delta * APBC sign, Mi (R,N) = i + r for r in disps.
    Twisted Nambu runs (uniform gauge): no Peierls/Wilson phases (uniform-gauge orbitals are periodic plane waves, the twist sits in
    the occupations), but the pair winding of the ansatz, W *= exp(i pi (nx (2x + dx)/Lx + ny (2y + dy)/Ly)), so that a condensate with
    centre-of-mass momentum 2 pi n/L gives a real plateau (co-moving pair correlation)."""
    N = Lx * Ly
    nx_, ny_ = wind; tw = nx_ != 0 or ny_ != 0
    I = np.arange(N); J = np.zeros((4, N), int); W = np.zeros((4, N), complex if tw else float)
    for a, (dx, dy, s) in enumerate(((1, 0, 1.0), (-1, 0, 1.0), (0, 1, -1.0), (0, -1, -1.0))):
        for i in range(N):
            x, y = i % Lx, i // Lx
            J[a, i] = (x + dx) % Lx + Lx * ((y + dy) % Ly)
            ph = ((-1.0) ** ((x + dx) // Lx) if apbcx else 1.0) * ((-1.0) ** ((y + dy) // Ly) if apbcy else 1.0)
            W[a, i] = s * ph * (np.exp(1j * np.pi * (nx_ * (2 * x + dx) / Lx + ny_ * (2 * y + dy) / Ly)) if tw else 1.0)
    Mi = np.array([[(i % Lx + rx) % Lx + Lx * ((i // Lx + ry) % Ly) for i in range(N)] for rx, ry in disps])
    # APBC: translating the second pair by r across the boundary flips the sign of b_{m,m+delta} once per crossing of BOTH sites ->
    # pair-pair sign (+1)^2; the bond-internal sign is in W. Translation of a whole pair is sign-free.
    return tuple(map(jnp.asarray, (I, J, W, Mi)))
