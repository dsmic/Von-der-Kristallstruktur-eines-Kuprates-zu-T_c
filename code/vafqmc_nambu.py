"""VAFQMC with a BCS (Nambu) mean-field state (Sorella arXiv:2101.07045 Eq. 21), Ising HS fields. Used via vafqmc_par.py --nambu.

Particle-hole transformation of the down spins, c_{i dn} = d_i^+  ->  one Slater determinant in 2N Nambu orbitals
(index i: up electron at site i, N+i: d particle = down hole at site i):
  kinetic   sum h_ij c+_idn c_jdn = tr h - sum_ij h_ij d+_j d_i      -> block -h^T
  pairing   D_ij (c+_iup c+_jdn + h.c.) = D_ij c+_iup d_j + h.c.     -> off-diagonal blocks
  mu, AF    -mu (n_up + n_dn) -> diag(-mu, +mu) (+const); s D_AF stag n_s -> diag(+D_AF stag, +D_AF stag) (+const)
  HS        exp(lam s (n_up - n_dn)) = exp(-lam s) exp(lam s (n_up + n_d))  -> D = diag(e^{lam s}, e^{lam s}), scalar e^{-lam s}
The BCS state of H_BdG = N lowest orbitals of the 2N x 2N Nambu matrix; at Delta = 0 with mu in the gap it is the canonical
Slater state. Mixed Green's function M = R (L^+ R)^-1 L^+, <c+_a c_b> = M[b, a] (Nambu indices); E_L, P_d, G(r) by Wick.

Contents:
  nambu_builder   parameters alpha (t, t', t'', D_AF, mu, Delta) of the propagator, alpha0 (t'0, t''0, D_AF0, mu0, Delta0) of the
                  BCS state, w, c; options: twist A, Ay (uniform gauge), pair winding wind = (nx, ny) (pair momentum 2 pi n/L),
                  stripe profiles (stripe = P: sm, sv, sm0, sv0); build.dA = first-order twist response (also transverse modes),
                  build.phi_gap = BdG gap of the BCS state
  make_funcs      unprojected E_L, N_L, current, P_d, G(r)
  make_proj       number projection P_N0 = 1/Nq sum_q exp(i phi_q (N - N0)), phi_q = pi q / Nq (projects onto N0 mod 2 Nq):
                  E_L, P_d, pairs, G(r), nbar / nbar_edge (sector centre and aliasing edge for --mu_center)
  make_sweep      Metropolis with the unprojected weight (rank-2 Woodbury per flip)
  make_sweep_proj Metropolis with the projected weight |w_proj| (per-q states; K > 0: delayed updates of the Nambu Green's function)
  gr_from_M, pd_from_M, pd_GG_from_Gr, pair_s_from_M   estimators;  make_rho_local_n   stiffness d<J>/dA (twisted base)
Tests: test_twist_exact.py, test_twist_free.py, test_rho_twist.py, test_rhoT_twist.py, test_psample.py, test_stripe_nambu.py
(and code/test_nambu_exact.py, code/test_pd_nambu.py). Pitfalls (aliasing, sign at U 8, open shells): notes/tutorial_vafqmc.md.
"""
import os
import numpy as np
import jax, jax.numpy as jnp
from jax import lax
from vafqmc import hopping, cholqr, QR, field_lw, field_flip


def nambu_builder(Lx, Ly, N_target, U, n, tau, tp=0.0, tpp=0.0, apbcx=False, A=0.0, mu0=0.0, d0=0.1, af0=0.0, phibreak=0.0, seed=0,
                  pairing=None, Ay=0.0, wind=(0, 0), stripe=0, stripe_dir="x", m0=0.5, v0=0.2, af=0.1):
    """theta: alpha = (t, t', t'', D_AF, mu, D_d) for the propagator H_MF, alpha0 = (t'0, t''0, D_AF0, mu0, D_d0) for the BCS state,
    w (n) time steps, c HS scale. Returns theta0, build(theta) -> dict(T (n+1, 2N, 2N) real/imag, a (n, N), phi (2N, N)).
    Twist (uniform gauge): Peierls phases A (per x step) and Ay (per y step) on all hoppings, total twist theta = A Lx, Ay Ly.
    wind = (nx, ny): pair phase winding, the pairing term D_ij c+_iup c+_jdn gets exp(i pi (nx (x_i + x_j)/Lx + ny (y_i + y_j)/Ly))
    (unwrapped bond coordinates) = pair centre-of-mass momentum (2 pi nx/Lx, 2 pi ny/Ly); with n = round(theta/pi) the pairs carry
    the smallest supercurrent (lowest branch of E(theta) of a superconductor).
    stripe = P > 0: additional column profiles (period P along stripe_dir) as in vafqmc_mf (Sorella's stripe ansatz), leaves sm, sv (H_MF)
    and sm0, sv0 (BCS state): spin field s m_c stag_i, charge potential v_c - mean(v). Nambu: up block + m stag + v, d (down hole) block
    + m stag - v. The uniform D_AF entries stay (redundant with the mean of m)."""
    N = Lx * Ly
    K1 = hopping(Lx, Ly, 0.0, 0.0, apbcx=apbcx, A=A, Ay=Ay)
    K2 = hopping(Lx, Ly, 1.0, 0.0, apbcx=apbcx, A=A, Ay=Ay) - K1
    K3 = hopping(Lx, Ly, 0.0, 1.0, apbcx=apbcx, A=A, Ay=Ay) - K1
    nx_, ny_ = wind
    cplx = np.iscomplexobj(K1) or nx_ != 0 or ny_ != 0
    stag = np.array([(-1.0) ** (i % Lx + i // Lx) for i in range(N)])
    wph = lambda xa, ya, xb, yb: np.exp(1j * np.pi * (nx_ * (xa + xb) / Lx + ny_ * (ya + yb) / Ly)) if cplx else 1.0
    Dd = np.zeros((N, N), complex if cplx else float)        # d-wave pair matrix (singlet: symmetric), +1 on x bonds, -1 on y bonds
    for y in range(Ly):
        for x in range(Lx):
            i = x + Lx * y
            for (dx, dy, sgn) in ((1, 0, 1.0), (0, 1, -1.0)):
                j = (x + dx) % Lx + Lx * ((y + dy) % Ly)
                ph = ((-1.0) ** ((x + dx) // Lx) if (apbcx and dx) else 1.0) * wph(x, y, x + dx, y + dy)
                Dd[i, j] += sgn * ph; Dd[j, i] += sgn * ph
    pairing = pairing or ("s" if U < 0 else "d")
    if pairing == "s":   # on-site singlet pairing (attractive Hubbard): Delta_i c+_iup c+_idn
        Dd = np.diag([wph(i % Lx, i // Lx, i % Lx, i // Lx) * 1.0 for i in range(N)]).astype(complex if cplx else float)
    noise = phibreak * np.random.default_rng(seed).standard_normal(N)
    if stripe:
        L_ = Lx if stripe_dir == "x" else Ly
        assert L_ % stripe == 0, "stripe period must divide the cluster length"
        col = np.array([(i % Lx) if stripe_dir == "x" else (i // Lx) for i in range(N)]) % stripe
        Pm = jnp.asarray(np.eye(stripe)[col]); cc = np.arange(stripe)
    K1, K2, K3, stag, Dd, noise = map(jnp.asarray, (K1, K2, K3, stag, Dd, noise))
    def sfield(th, suffix):   # (spin-field profile m_i, charge potential v_i) on the sites, zero without stripes
        if not stripe: return 0.0, 0.0
        m_, v_ = th["sm" + suffix], th["sv" + suffix]
        return Pm @ m_, Pm @ (v_ - jnp.mean(v_))
    theta0 = {"alpha": jnp.array([1.0, tp, tpp, 0.0, mu0, 0.0]), "alpha0": jnp.array([tp, tpp, af0, mu0, d0]),
              "w": jnp.zeros(n), "c": jnp.array(1.0)}
    if stripe:
        theta0.update(sm=jnp.asarray(af * np.sin(2 * np.pi * cc / stripe)), sv=jnp.zeros(stripe),
                      sm0=jnp.asarray(m0 * np.sin(2 * np.pi * cc / stripe)), sv0=jnp.asarray(v0 * np.cos(4 * np.pi * cc / stripe)))

    def hbdg(t, t2, t3, daf, mu, dd, extra=0.0, sf=(0.0, 0.0)):
        h = t * K1 + t2 * K2 + t3 * K3
        up = h + jnp.diag(daf * stag - mu + extra + sf[0] * stag + sf[1])
        dn = -h.T + jnp.diag(daf * stag + mu + extra + sf[0] * stag - sf[1])
        off = dd * Dd
        return jnp.block([[up, off], [off.conj().T, dn]])

    def build(th):
        t, t2, t3, daf, mu, dd = th["alpha"]
        h = tau * jax.nn.softmax(th["w"])
        hp = jnp.concatenate([jnp.zeros(1), h])
        ts = jnp.concatenate([(hp[1:] + hp[:-1]) / 2, h[-1:] / 2])
        T = ts[:, None, None] * hbdg(t, t2, t3, daf, mu, dd, sf=sfield(th, ""))[None]            # (n+1, 2N, 2N)
        # Ising HS: repulsive U > 0 couples to n_up - n_dn (Nambu: e^{lam s} on up and d rows, scalar e^{-lam s});
        # attractive U < 0 couples to n_up + n_dn - 1 (Nambu: e^{lam s} on up rows, e^{-lam s} on d rows, no scalar) -> a_d = sign(U) a
        a = (th["c"] * jnp.arccosh(jnp.exp(abs(U) * h / 2)))[:, None] * jnp.ones((1, N))
        t2o, t3o, dafo, muo, ddo = th["alpha0"]
        e, v = jnp.linalg.eigh(hbdg(1.0, t2o, t3o, dafo, muo, ddo, extra=noise, sf=sfield(th, "0")))
        phi = v[:, :N]
        p = {"T": jnp.real(T), "a": a, "a_d": (1.0 if U > 0 else -1.0) * a, "phi": jnp.real(phi)}
        if cplx or True:
            p.update(Ti=jnp.imag(T), phi_i=jnp.imag(phi))
        return p
    def phi_gap(th):   # BdG level gap at the Nambu Fermi level (N of 2N levels occupied) of the BCS-state Hamiltonian
        t2o, t3o, dafo, muo, ddo = th["alpha0"]
        e = np.linalg.eigvalsh(np.asarray(hbdg(1.0, t2o, t3o, dafo, muo, ddo, extra=noise, sf=sfield(th, "0"))))
        return float(e[N] - e[N - 1])
    build.phi_gap = phi_gap
    def dA_parts(th, ddir="x", m=0):
        """First-order change of T (BdG) and phi under an additional (transversally modulated, mode m) twist along ddir at fixed
        theta, around the base twist (A, Ay) of the builder. Up block: dK, d block: -dK^T (down holes); the pairing block is kept
        fixed (condensate phase not relaxed = Meissner). dphi from first-order perturbation theory over occupied-unoccupied Nambu pairs."""
        from vafqmc_rho import mod_matrix
        hd = dict(apbcx=apbcx, deriv=True, ddir=ddir, A=A, Ay=Ay)
        D1 = hopping(Lx, Ly, 0.0, 0.0, **hd); D2f = hopping(Lx, Ly, 1.0, 0.0, **hd); D3f = hopping(Lx, Ly, 0.0, 1.0, **hd)
        if m:
            f1 = mod_matrix(Lx, Ly, 0.0, 0.0, apbcx, False, ddir, m); f2 = mod_matrix(Lx, Ly, 1.0, 0.0, apbcx, False, ddir, m)
            f3 = mod_matrix(Lx, Ly, 0.0, 1.0, apbcx, False, ddir, m)
            D2 = D2f * f2 - D1 * f1; D3 = D3f * f3 - D1 * f1; D1 = D1 * f1
        else:
            D2 = D2f - D1; D3 = D3f - D1
        D1, D2, D3 = map(jnp.asarray, (D1, D2, D3))
        def blk(dk):
            Z = jnp.zeros_like(dk)
            return jnp.block([[dk, Z], [Z, -dk.T]])
        t, t2, t3 = th["alpha"][0], th["alpha"][1], th["alpha"][2]
        hh = tau * jax.nn.softmax(th["w"]); hp = jnp.concatenate([jnp.zeros(1), hh])
        ts = jnp.concatenate([(hp[1:] + hp[:-1]) / 2, hh[-1:] / 2])
        dT = ts[:, None, None] * blk(t * D1 + t2 * D2 + t3 * D3)[None]
        t2o, t3o, dafo, muo, ddo = th["alpha0"]
        e, v = jnp.linalg.eigh(hbdg(1.0, t2o, t3o, dafo, muo, ddo, extra=noise, sf=sfield(th, "0")))
        occ, un = v[:, :N], v[:, N:]
        dH0 = blk(D1 + t2o * D2 + t3o * D3)
        X = (un.conj().T @ dH0 @ occ) / (e[None, :N] - e[N:, None])
        return {"T": dT, "phi": un @ X}
    build.dA = dA_parts
    def phi_occ(th):   # occupied Nambu subspace (N lowest of 2N) of the BCS-state Hamiltonian
        t2o, t3o, dafo, muo, ddo = th["alpha0"]
        return [np.linalg.eigh(np.asarray(hbdg(1.0, t2o, t3o, dafo, muo, ddo, extra=noise, sf=sfield(th, "0"))))[1][:, :N]]
    build.phi_occ = phi_occ
    return theta0, build


def _E(params):
    T = 0.5 * (params["T"] + jnp.swapaxes(params["T"], -1, -2)) + 0.5j * (params["Ti"] - jnp.swapaxes(params["Ti"], -1, -2))
    return jax.vmap(jax.scipy.linalg.expm)(-T)                                    # (n+1, 2N, 2N)


def propagate(params, x):
    """x: (n, N) Ising fields -> (R, log|C|, log scalar) with U(x) phi = R C (QR every QR layers) times exp(-sum lam x)."""
    E = _E(params); a = params["a"]; ad = params.get("a_d", a); n = a.shape[0]
    R = E[0] @ (params["phi"] + 1j * params["phi_i"])
    def body(c, inp):
        R, la = c
        El, al, adl, xl = inp
        R = El @ (jnp.concatenate([jnp.exp(al * xl), jnp.exp(adl * xl)])[:, None] * R)
        if QR:
            Q, l = cholqr(R); return (Q, la + l), None
        return (R, la), None
    (R, la), _ = lax.scan(body, (R, 0.0), (E[1:], a, ad, x))
    return R, la, -jnp.sum(0.5 * (a + ad) * x) + field_lw(params, x)


def phase_diag(phi, N):   # e^{i phi (N_op - N)} in the Nambu basis: up rows e^{i phi}, d rows (down holes) e^{-i phi}
    return jnp.concatenate([jnp.full((N,), jnp.exp(1j * phi)), jnp.full((N,), jnp.exp(-1j * phi))])


def make_logdens_phase(N, phi):
    """log|w_phi(x)|, w_phi = <BCS|U^+ e^{i phi N_op} U|BCS>: sampling weight of --phase. Where a real w has a zero, |w_phi| ~ phi |(N_L - N) w| stays finite, so near
    the nodes the configurations are visited more often and weighted with w / |w_phi| (elsewhere |w_phi| can be smaller than |w|). phi ~ 0.6 / sqrt(Var N): 0.25 on 24x8, 0.22 on 16x16."""
    def ld(params, xx):
        R, lr, sr = propagate(params, xx[1]); Lm, ll, sl = propagate(params, xx[0])
        return jnp.linalg.slogdet(Lm.conj().T @ (phase_diag(phi, N).astype(R.dtype)[:, None] * R))[1] + lr + ll + sr + sl
    return ld


def make_funcs(h, U, mu_meas=0.0, dh=None):
    """Local energy of H (and particle number); h: N x N hopping (complex with twist). Returns eloc(params, xx) ->
    (E_L, phase, log|w|), nloc, jloc, logdens."""
    h = jnp.asarray(h); N = h.shape[0]; trh = jnp.trace(h)
    dh = None if dh is None else jnp.asarray(dh)

    def parts(params, xx):
        R, lr, sr = propagate(params, xx[1]); Lm, ll, sl = propagate(params, xx[0])
        Lh = Lm.conj().T; O = Lh @ R
        ph, ld = jnp.linalg.slogdet(O)
        M = R @ jnp.linalg.solve(O, Lh)
        return M, ph, ld + lr + ll + sr + sl

    def eloc(params, xx):
        M, ph, lw = parts(params, xx)
        Mu, Md, Mud, Mdu = M[:N, :N], M[N:, N:], M[:N, N:], M[N:, :N]
        ekin = jnp.sum(h * Mu.T) + trh - jnp.sum(h * Md)
        nu, nd_ = jnp.diag(Mu), jnp.diag(Md)
        epot = U * jnp.sum(nu - (nu * nd_ - jnp.diag(Mdu) * jnp.diag(Mud)))
        return ekin + epot, ph, lw

    def nloc(params, xx):
        M, ph, lw = parts(params, xx)
        return jnp.sum(jnp.diag(M[:N, :N])) + N - jnp.sum(jnp.diag(M[N:, N:])), ph, lw

    def jloc(params, xx):
        M, ph, lw = parts(params, xx)
        return jnp.sum(dh * M[:N, :N].T) + jnp.trace(dh) - jnp.sum(dh * M[N:, N:]), ph, lw

    def logdens(params, xx):
        return parts(params, xx)[2]

    def eloc_gc(params, xx):   # local H - mu N (grand canonical objective), one Green's function
        M, ph, lw = parts(params, xx)
        Mu, Md, Mud, Mdu = M[:N, :N], M[N:, N:], M[:N, N:], M[N:, :N]
        nu, nd_ = jnp.diag(Mu), jnp.diag(Md)
        e = jnp.sum(h * Mu.T) + trh - jnp.sum(h * Md) + U * jnp.sum(nu - (nu * nd_ - jnp.diag(Mdu) * jnp.diag(Mud)))
        return e - mu_meas * (jnp.sum(nu) + N - jnp.sum(nd_)), ph, lw
    def pairs(params, xx):   # (<Delta^2>_L, C[i, j]) for the unprojected state
        M, ph, lw = parts(params, xx)
        C = pair_s_from_M(M, N)
        return jnp.sum(C) / N ** 2, C, ph, lw
    def gr(params, xx, Tj):   # normal G(r), unprojected
        M, ph, lw = parts(params, xx)
        return gr_from_M(M, Tj, N), ph, lw
    def pair_d(params, xx, spec):   # d-wave P_d(r), unprojected (same signature as the canonical eloc_fn.pair)
        M, ph, lw = parts(params, xx)
        return pd_from_M(M, spec, N), ph, lw
    eloc_gc.jloc = jloc; eloc_gc.nloc = nloc; eloc_gc.eloc = eloc; eloc_gc.pairs = pairs; eloc_gc.pair = pair_d; eloc_gc.gr = gr
    return eloc, nloc, jloc, logdens, eloc_gc


def pair_s_from_M(M, Ns):
    """On-site pair correlations (s-wave) from the Nambu mixed Green's function M (<psi+_a psi_b> = M[b, a]):
    Delta_i = c_idn c_iup = psi+_{N+i} psi_i (one-body in Nambu space), Wick:
      <Delta+_i Delta_j> = M[N+i,i] M[j,N+j] + M[j,i] (delta_ij - M[N+i,N+j])
      <Delta_i Delta+_j> = M[i,N+i] M[N+j,j] + M[N+j,N+i] (delta_ij - M[i,j]).
    Returns C[i, j] = (<Delta+_i Delta_j> + <Delta_i Delta+_j>) / 4 (Ns x Ns); P(r) = (1/Ns) sum_i C[i, i+r], <Delta^2> = sum_ij C / Ns^2
    (conventions of Du, Sun, Xie, He arXiv:2610.06319; U = 0, 4x4 5+5: <Delta^2> = 1/64)."""
    I = jnp.eye(Ns, dtype=M.dtype)
    Mu, Md, Mud, Mdu = M[:Ns, :Ns], M[Ns:, Ns:], M[:Ns, Ns:], M[Ns:, :Ns]
    a1 = jnp.diag(Mdu)[:, None] * jnp.diag(Mud)[None, :] + Mu.T * (I - Md)        # [i, j]: M[N+i,i] M[j,N+j] + M[j,i](d - M[N+i,N+j])
    a2 = jnp.diag(Mud)[:, None] * jnp.diag(Mdu)[None, :] + Md.T * (I - Mu)        # M[i,N+i] M[N+j,j] + M[N+j,N+i](d - M[i,j])
    return 0.25 * (a1 + a2)


def gr_from_M(M, Tj, Ns):
    """spin-averaged, translation-averaged normal one-body function G(r) = (1/N) sum_i <c+_{i s} c_{i+r s}> from the Nambu M
    (<psi+_a psi_b> = M[b, a]; up: <c+_i c_j> = M[j, i]; down: <c+_i c_j> = delta_ij - M[N+i, N+j]); Tj[r, i] = site i + r."""
    i = jnp.arange(Ns)[None, :]
    up = M[Tj, i]                                   # M[i+r, i]
    dn = (Tj == i).astype(M.dtype) - M[Ns + i, Ns + Tj]
    return 0.5 * jnp.mean(up + dn, axis=1)


def pd_GG_from_Gr(Gr, spec, Lx, Ly):
    """normal (unconnected) part of P_d from a translation-invariant spin-symmetric G(r) (numpy, host): same operator as pd_from_M,
    <b+_ab b_cd>_GG = G_ac G_bd + G_ad G_bc. P_d^vert = P_d - P_d^GG removes the free-fermion background (zero for a Slater state)."""
    I, J, W, Mi = [np.asarray(t) for t in spec[:4]]; Ns = Lx * Ly; Gr = np.asarray(Gr)
    x = np.arange(Ns) % Lx; y = np.arange(Ns) // Lx
    D = ((x[None, :] - x[:, None]) % Lx) + Lx * ((y[None, :] - y[:, None]) % Ly)
    G = Gr[D]                                       # G[i, j] = G(r_j - r_i)
    out = []
    for m in Mi:
        tot = 0.0
        for a in range(4):
            for b in range(4):
                j = J[a]; l = J[b][m]
                tot = tot + np.sum(W[a] * np.conj(W[b][m]) * (G[I, m] * G[j, l] + G[I, l] * G[j, m]))
        out.append(0.25 * tot / Ns)
    return np.array(out)


def pd_from_M(M, spec, Ns):
    """d-wave pair correlations P_d(r) = (1/N) sum_i <D+_i D_{i+r}> from the Nambu Green's function (G_ab = <psi+_a psi_b> = M[b, a]),
    same convention as vafqmc.make_funcs.pair_fn: D+_i = 1/2 sum_delta s_delta w b+_{i,i+delta}, b+_ij = (c+_iu c+_jd - c+_id c+_ju)/sqrt2.
    Nambu: b+_ij = (psi+_i psi_{N+j} + psi+_j psi_{N+i})/sqrt2, b_kl = (psi+_{N+l} psi_k + psi+_{N+k} psi_l)/sqrt2 (one-body);
    Wick: <psi+_p psi_q psi+_r psi_s> = G_pq G_rs + G_ps (delta_qr - G_rq). Reduces to pair_fn without pairing."""
    G = M.T
    I, J, W, Mi = spec[:4]
    def one(m):
        Jm = J[:, m]; Wm = W[:, m]; tot = 0.0
        for a in range(4):
            j = J[a]; wa = W[a]
            for b in range(4):
                l = Jm[b]; wb = Wm[b]; t = 0.0
                for (pp, qq, qs) in ((I, Ns + j, j), (j, Ns + I, I)):
                    for (rr, ss, rs) in ((Ns + l, m, l), (Ns + m, l, m)):
                        t = t + G[pp, qq] * G[rr, ss] + G[pp, ss] * ((qs == rs).astype(G.dtype) - G[rr, qq])
                tot = tot + jnp.sum(0.5 * wa * jnp.conj(wb) * t)
        return 0.25 * tot / I.shape[0]
    P = jax.vmap(one)(Mi)
    return P * spec[4].astype(P.dtype) if len(spec) > 4 else P          # twist: Wilson line exp(-2i A.r) between the pair centres


def make_proj(h, U, N0, Nq):
    """Number-projected estimator (way 2): Psi = P_N0 U(x)|BCS>, P_N0 = 1/Nq sum_q exp(i phi_q (N - N0)), phi_q = 2 pi q / Nq.
    exp(i phi N) = exp(i phi Ns) exp(i phi (N_up - N_d)) is one-body in Nambu space: ket R -> diag(e^{i phi}, e^{-i phi}) R.
    w_proj = C/Nq sum_q e^{i phi_q (Ns - N0)} det(L^+ D_q R);  E_L = sum_q w_q E_q / sum_q w_q with E_q the local energy for ket D_q R
    ([H, N] = 0). Returns eloc_proj(params, xx) -> (E_L of H, phase of w_proj, log|w_proj|); sampling stays with the unprojected |w|
    (logdens of make_funcs), the reweighting exp(log|w_proj| - log|w|) is applied by the caller (batch_eval / local_parts).
    Half grid phi_q = pi q / Nq (only even N): exact if 2 Nq > spread of N around N0; Nq >= Ns + 1 is always exact."""
    h = jnp.asarray(h); Ns = h.shape[0]; trh = jnp.trace(h)
    # only even N occur (singlet BCS state; HS fields conserve N, the propagator d-field changes N by 2): phi_q = pi q / Nq
    # projects onto N = N0 mod 2 Nq with half the phase points of the full grid
    assert N0 % 2 == 0, "only even N0 (singlet BCS)"
    phis = jnp.pi * jnp.arange(Nq) / Nq

    def energy(M):
        Mu, Md, Mud, Mdu = M[:Ns, :Ns], M[Ns:, Ns:], M[:Ns, Ns:], M[Ns:, :Ns]
        nu, nd_ = jnp.diag(Mu), jnp.diag(Md)
        return jnp.sum(h * Mu.T) + trh - jnp.sum(h * Md) + U * jnp.sum(nu - (nu * nd_ - jnp.diag(Mdu) * jnp.diag(Mud)))

    def eloc_proj(params, xx):
        R, lr, sr = propagate(params, xx[1]); Lm, ll, sl = propagate(params, xx[0])
        Lh = Lm.conj().T
        def one(phi):
            dq = jnp.concatenate([jnp.full((Ns,), jnp.exp(1j * phi)), jnp.full((Ns,), jnp.exp(-1j * phi))]).astype(R.dtype)
            Rq = dq[:, None] * R; O = Lh @ Rq
            ph, ld = jnp.linalg.slogdet(O)
            M = Rq @ jnp.linalg.solve(O, Lh)
            lw = ld + jnp.log(ph) + 1j * phi * (Ns - N0)
            return energy(M), lw
        eq, lwq = jax.vmap(one)(phis)
        mx = jnp.max(jnp.real(lwq)); wq = jnp.exp(lwq - mx); W = jnp.sum(wq)
        E = jnp.sum(wq * eq) / W
        lw_tot = mx + jnp.log(jnp.abs(W)) - jnp.log(Nq) + lr + ll + sr + sl
        return E, W / jnp.abs(W), jnp.real(lw_tot)

    def pairs_proj(params, xx):   # projected (<Delta^2>_L, C): sum_q w_q C_q / sum_q w_q  ([Delta+_i Delta_j, N] = 0)
        R, lr, sr = propagate(params, xx[1]); Lm, ll, sl = propagate(params, xx[0])
        Lh = Lm.conj().T
        def one(phi):
            dq = jnp.concatenate([jnp.full((Ns,), jnp.exp(1j * phi)), jnp.full((Ns,), jnp.exp(-1j * phi))]).astype(R.dtype)
            Rq = dq[:, None] * R; O = Lh @ Rq
            ph, ld = jnp.linalg.slogdet(O)
            M = Rq @ jnp.linalg.solve(O, Lh)
            return pair_s_from_M(M, Ns), ld + jnp.log(ph) + 1j * phi * (Ns - N0)
        Cq, lwq = jax.vmap(one)(phis)
        mx = jnp.max(jnp.real(lwq)); wq = jnp.exp(lwq - mx); W = jnp.sum(wq)
        C = jnp.sum(wq[:, None, None] * Cq, axis=0) / W
        lw_tot = mx + jnp.log(jnp.abs(W)) - jnp.log(Nq) + lr + ll + sr + sl
        return jnp.sum(C) / Ns ** 2, C, W / jnp.abs(W), jnp.real(lw_tot)
    def pair_d_proj(params, xx, spec):   # projected d-wave P_d(r)
        R, lr, sr = propagate(params, xx[1]); Lm, ll, sl = propagate(params, xx[0])
        Lh = Lm.conj().T
        def one(phi):
            dq = jnp.concatenate([jnp.full((Ns,), jnp.exp(1j * phi)), jnp.full((Ns,), jnp.exp(-1j * phi))]).astype(R.dtype)
            Rq = dq[:, None] * R; O = Lh @ Rq
            ph, ld = jnp.linalg.slogdet(O)
            return pd_from_M(Rq @ jnp.linalg.solve(O, Lh), spec, Ns), ld + jnp.log(ph) + 1j * phi * (Ns - N0)
        Pq, lwq = jax.vmap(one)(phis)
        mx = jnp.max(jnp.real(lwq)); wq = jnp.exp(lwq - mx); W = jnp.sum(wq)
        lw_tot = mx + jnp.log(jnp.abs(W)) - jnp.log(Nq) + lr + ll + sr + sl
        return jnp.sum(wq[:, None] * Pq, axis=0) / W, W / jnp.abs(W), jnp.real(lw_tot)
    def nbar(params, xx):   # amplitude-weighted mean particle number of U(x)|BCS> from the Nq phase values (sectors aliased mod 2 Nq)
        R, lr, sr = propagate(params, xx[1]); Lm, ll, sl = propagate(params, xx[0])
        Lh = Lm.conj().T
        def one(phi):
            dq = jnp.concatenate([jnp.full((Ns,), jnp.exp(1j * phi)), jnp.full((Ns,), jnp.exp(-1j * phi))]).astype(R.dtype)
            ph, ld = jnp.linalg.slogdet(Lh @ (dq[:, None] * R))
            return ld + jnp.log(ph) + 1j * phi * Ns
        lwq = jax.vmap(one)(phis)
        aq = jnp.exp(lwq - jnp.max(jnp.real(lwq)))
        m = jnp.arange(Nq)
        cm = jnp.abs(jnp.exp(-2j * jnp.pi * m[:, None] * m[None, :] / Nq).astype(aq.dtype) @ aq)              # |c_m|, N = 2m mod 2Nq
        dN = 2 * (((m - (N0 // 2) % Nq + Nq // 2) % Nq) - Nq // 2)                          # N - N0 wrapped to [-Nq, Nq)
        nb_ = N0 + jnp.sum(dN * cm) / jnp.sum(cm)
        return nb_
    def nbar_edge(params, xx):   # weight at the aliasing edge |N - N0| = Nq relative to the largest sector (should be << 1e-2)
        R, lr, sr = propagate(params, xx[1]); Lm, ll, sl = propagate(params, xx[0])
        Lh = Lm.conj().T
        def one(phi):
            dq = jnp.concatenate([jnp.full((Ns,), jnp.exp(1j * phi)), jnp.full((Ns,), jnp.exp(-1j * phi))]).astype(R.dtype)
            ph, ld = jnp.linalg.slogdet(Lh @ (dq[:, None] * R))
            return ld + jnp.log(ph) + 1j * phi * Ns
        lwq = jax.vmap(one)(phis)
        aq = jnp.exp(lwq - jnp.max(jnp.real(lwq)))
        m = jnp.arange(Nq)
        cm = jnp.abs(jnp.exp(-2j * jnp.pi * m[:, None] * m[None, :] / Nq).astype(aq.dtype) @ aq)
        dN = 2 * (((m - (N0 // 2) % Nq + Nq // 2) % Nq) - Nq // 2)
        return jnp.max(jnp.where(jnp.abs(dN) >= Nq - 2, cm, 0.0)) / jnp.max(cm)
    def gr_proj(params, xx, Tj):   # projected normal G(r)
        R, lr, sr = propagate(params, xx[1]); Lm, ll, sl = propagate(params, xx[0])
        Lh = Lm.conj().T
        def one(phi):
            dq = jnp.concatenate([jnp.full((Ns,), jnp.exp(1j * phi)), jnp.full((Ns,), jnp.exp(-1j * phi))]).astype(R.dtype)
            Rq = dq[:, None] * R; O = Lh @ Rq
            ph, ld = jnp.linalg.slogdet(O)
            return gr_from_M(Rq @ jnp.linalg.solve(O, Lh), Tj, Ns), ld + jnp.log(ph) + 1j * phi * (Ns - N0)
        Gq, lwq = jax.vmap(one)(phis)
        mx = jnp.max(jnp.real(lwq)); wq = jnp.exp(lwq - mx); W = jnp.sum(wq)
        lw_tot = mx + jnp.log(jnp.abs(W)) - jnp.log(Nq) + lr + ll + sr + sl
        return jnp.sum(wq[:, None] * Gq, axis=0) / W, W / jnp.abs(W), jnp.real(lw_tot)
    eloc_proj.pairs = pairs_proj; eloc_proj.pair = pair_d_proj; eloc_proj.nbar = nbar; eloc_proj.nbar_edge = nbar_edge; eloc_proj.gr = gr_proj
    return eloc_proj


def make_sweep(phase=0.0):
    """Metropolis over all Ising fields (bra layers, ket layers) with rank-2 updates (rows i and N+i). phase: sample |w_phi| (make_logdens_phase) instead of |w|."""
    def one_chain(key, params, F, xx):
        a = params["a"]; ad = params.get("a_d", a); L, N = a.shape
        lam = jnp.concatenate([a, a[::-1]]); lamd = jnp.concatenate([ad, ad[::-1]]); z = jnp.concatenate([xx[1], xx[0][::-1]])
        phi = params["phi"] + 1j * params["phi_i"]
        Kz = jnp.concatenate([params["K"], params["K"][:, ::-1]], 1) if "K" in params else None   # field coupling per layer in the order of z
        def back(G, k):
            new = (G * jnp.concatenate([jnp.exp(lam[k] * z[k]), jnp.exp(lamd[k] * z[k])])[None, :]) @ F[k]
            if QR: new = lax.cond(k % QR == 0, lambda t: cholqr(t.T)[0].T, lambda t: t, new)
            return new, G
        G_top = phi.conj().T @ F[2 * L]
        if QR: G_top = cholqr(G_top.T)[0].T
        _, Gall = lax.scan(back, G_top, jnp.arange(2 * L - 1, -1, -1)); Gall = Gall[::-1]
        B0 = F[0] @ phi
        if QR: B0 = cholqr(B0)[0]
        keys = jax.random.split(key, 2 * L)
        def layer(B, inp):
            k, kk, Gk = inp
            zk, lk, lkd = z[k], lam[k], lamd[k]
            d = jnp.exp(lk * zk); dd = jnp.exp(lkd * zk)
            Oinv = jnp.linalg.inv(Gk @ (jnp.concatenate([d, dd])[:, None] * B))
            k1, k2 = jax.random.split(kk); perm = jax.random.permutation(k1, N); us = jax.random.uniform(k2, (N,))
            def site(j, c):
                zk, d, dd, Oi, nacc = c
                i = perm[j]; rows = jnp.array([i, N + i])
                fac = jnp.exp(-2.0 * lk[i] * zk[i]); facd = jnp.exp(-2.0 * lkd[i] * zk[i])
                Dl = jnp.diag(jnp.stack([d[i] * (fac - 1.0), dd[i] * (facd - 1.0)]))   # row factors up / d (repulsive: equal)
                Bi = B[rows, :]                       # (2, N)
                Gi = Gk[:, rows]                      # (N, 2)
                X = Oi @ Gi                           # (N, 2)
                S = jnp.eye(2, dtype=X.dtype) + Dl.astype(X.dtype) @ (Bi @ X)     # (2, 2); dtype: f32 runs keep complex64
                # scalar factor exp(-(lam + lam_d)/2 s): s -> -s gives exp((lam + lam_d) s) (repulsive exp(2 lam s), attractive 1)
                r = jnp.linalg.det(S) * jnp.exp((lk[i] + lkd[i]) * zk[i])
                pr = jnp.abs(r) if Kz is None else jnp.abs(r) * field_flip(Kz[:, k], zk, i)
                acc = us[j] < pr
                Oi_new = Oi - X @ jnp.linalg.solve(S, Dl.astype(X.dtype) @ (Bi @ Oi))   # Woodbury with C = Dl
                return (jnp.where(acc, zk.at[i].multiply(-1.0), zk), jnp.where(acc, d.at[i].multiply(fac), d),
                        jnp.where(acc, dd.at[i].multiply(facd), dd), jnp.where(acc, Oi_new, Oi), nacc + acc)
            zk, d, dd, _, nacc = lax.fori_loop(0, N, site, (zk, d, dd, Oinv, 0))
            Bn = F[k + 1] @ (jnp.concatenate([d, dd])[:, None] * B)
            if QR: Bn = lax.cond(k % QR == QR - 1, lambda t: cholqr(t)[0], lambda t: t, Bn)
            return Bn, (zk, nacc)
        _, (znew, naccs) = lax.scan(layer, B0, (jnp.arange(2 * L), keys, Gall))
        return jnp.stack([znew[L:][::-1], znew[:L]]), jnp.sum(naccs) / (2 * L * N)

    @jax.jit
    def sweep(key, params, xs):
        E = _E(params); L = E.shape[0] - 1
        F = jnp.stack([E[0]] + [E[k] for k in range(1, L)] + [E[L] @ E[L] if not phase else E[L] @ (phase_diag(phase, E.shape[-1] // 2).astype(E.dtype)[:, None] * E[L])] + [E[2 * L - k] for k in range(L + 1, 2 * L)] + [E[0]])
        keys = jax.random.split(key, xs.shape[0])
        xs, acc = jax.vmap(one_chain, in_axes=(0, None, None, 0))(keys, params, F, xs)
        return xs, acc.mean()
    return sweep


def flip_ratios(params, xx):
    """w(x with field (k, i) flipped) / w(x) for all 2 L N fields, order as in make_sweep (ket layers 1..L, bra layers L..1); see vafqmc_ising.make_logdens_allflip."""
    a = params["a"]; ad = params.get("a_d", a); L, N = a.shape; lam = jnp.concatenate([a, a[::-1]]); lamd = jnp.concatenate([ad, ad[::-1]]); z = jnp.concatenate([xx[1], xx[0][::-1]]); phi = params["phi"] + 1j * params["phi_i"]; E = _E(params)
    F = lambda k: E[0] if k in (0, 2 * L) else E[L] @ E[L] if k == L else E[k] if k < L else E[2 * L - k]
    d = jnp.concatenate([jnp.exp(lam * z), jnp.exp(lamd * z)], 1); G = [cholqr((phi.conj().T @ F(2 * L)).T)[0].T]
    for k in range(2 * L - 1, 0, -1): G.append(cholqr(((G[-1] * d[k][None]) @ F(k)).T)[0].T)
    G = G[::-1]; B = cholqr(F(0) @ phi)[0]; out = []
    for k in range(2 * L):
        DB = d[k][:, None] * B; Y = jnp.linalg.solve(G[k] @ DB, G[k]); fu, fd = jnp.exp(-2 * lam[k] * z[k]) - 1, jnp.exp(-2 * lamd[k] * z[k]) - 1; Mm = lambda r, c: jnp.einsum("ij,ji->i", DB[r], Y[:, c])
        u, v = slice(0, N), slice(N, 2 * N); out.append(((1 + fu * Mm(u, u)) * (1 + fd * Mm(v, v)) - fu * fd * Mm(u, v) * Mm(v, u)) * jnp.exp((lam[k] + lamd[k]) * z[k]))
        if k < 2 * L - 1: B = cholqr(F(k + 1) @ DB)[0]
    return jnp.stack(out)


def make_logdens_allflip():   # see vafqmc_ising.make_logdens_allflip
    def ld(params, xx):
        R, lr, sr = propagate(params, xx[1]); Lm, ll, sl = propagate(params, xx[0]); return jnp.linalg.slogdet(Lm.conj().T @ R)[1] + lr + ll + sr + sl + jnp.log1p(jnp.sum(jnp.abs(flip_ratios(params, xx))))
    return ld


def make_sweep_proj(N0, Nq, cchunk=32, K=0):
    """Metropolis with the NUMBER-PROJECTED weight |w_proj(x)| = |sum_q e^{i phi_q (Ns - N0)} det(L^+ D_q R)| (phi_q = pi q / Nq as in
    make_proj; D_q = diag(e^{i phi}, e^{-i phi}) sits between the ket and bra halves: F_q[L] = E[L] D_q E[L]).
    Per q a separate Woodbury state (G_q, B_q, O_q^-1) and the relative weights w_q (with the CholeskyQR log scales, so that the
    q-sum is consistent); flip ratio = sum_q w_q det S_q / sum_q w_q times the scalar HS factor. Cost ~ Nq x make_sweep;
    chains are processed in chunks of cchunk (memory: Nq x 2L x N x 2N per chain).
    K > 0: delayed updates on the Nambu Green's function Gam = B O^-1 G (2N x 2N): flip ratio from the 2 x 2 block Gam[rows, rows],
    Gam = Gam0 - A Bm with 2K-wide buffers, GEMM flush every K sites (fixed schedule) -> O(N K) per flip instead of O(N^2); K ~ sqrt(N).
    Nq = 1 is the unprojected sampler (phi = 0 only)."""
    phis = jnp.pi * jnp.arange(Nq) / Nq

    shperm = os.environ.get("VAFQMC_SHPERM", "1") == "1"   # site order shared by all chains (unbatched indices: slices, not gathers)

    def one_chain(key, params, Fq, xx, pkey):
        a = params["a"]; ad = params.get("a_d", a); L, N = a.shape
        lam = jnp.concatenate([a, a[::-1]]); lamd = jnp.concatenate([ad, ad[::-1]]); z = jnp.concatenate([xx[1], xx[0][::-1]])
        phi = (params["phi"] + 1j * params["phi_i"]).astype(Fq.dtype)
        ph0 = (1j * phis * (N - N0)).astype(Fq.dtype)

        def prep(F):   # per q: bra-side G_k (QR-normalized) with accumulated log scales, ket start B_0 with its log scale
            def back(c, k):
                G, lg = c
                new = (G * jnp.concatenate([jnp.exp(lam[k] * z[k]), jnp.exp(lamd[k] * z[k])]).astype(G.dtype)[None, :]) @ F[k]
                if QR:
                    new, l = lax.cond(k % QR == 0, lambda t: (lambda q_: (q_[0].T, q_[1]))(cholqr(t.T)), lambda t: (t, jnp.zeros((), jnp.real(t).dtype)), new)
                    lg = lg + l
                return (new, lg), c
            G_top = phi.conj().T @ F[2 * L]; lg0 = jnp.zeros((), jnp.real(G_top).dtype)
            if QR:
                Qt, lg0 = cholqr(G_top.T); G_top = Qt.T
            _, (Gall, lgall) = lax.scan(back, (G_top, lg0), jnp.arange(2 * L - 1, -1, -1))
            B0 = F[0] @ phi; lb0 = jnp.zeros((), jnp.real(B0).dtype)
            if QR: B0, lb0 = cholqr(B0)
            return Gall[::-1], lgall[::-1], B0, lb0
        Gall, lgall, B0, lb0 = jax.vmap(prep)(Fq)              # (Nq, 2L, N, 2N), (Nq, 2L), (Nq, 2N, N), (Nq,)
        Gall = jnp.swapaxes(Gall, 0, 1); lgall = jnp.swapaxes(lgall, 0, 1)
        keys = jax.random.split(key, 2 * L); pkeys = jax.random.split(pkey, 2 * L)

        def layer(c, inp):
            B, lb = c
            k, kk, Gk, lgk, pk = inp
            zk, lk, lkd = z[k], lam[k], lamd[k]
            d = jnp.exp(lk * zk); dd = jnp.exp(lkd * zk)
            O = Gk @ (jnp.concatenate([d, dd]).astype(B.dtype)[None, :, None] * B)        # (Nq, N, N)
            sg, ld = jnp.linalg.slogdet(O)
            lw = ld + lgk + lb + jnp.log(sg) + ph0
            wr = jnp.exp(lw - jnp.max(jnp.real(lw)))
            Oinv = None if K else jnp.linalg.inv(O)
            k1, k2 = jax.random.split(kk); perm = jax.random.permutation(pk if shperm else k1, N); us = jax.random.uniform(k2, (N,))
            if K:   # delayed updates of the Nambu Green's function Gam = B O^-1 G (2N x 2N): Gam = Gam0 - A Bm, buffers 2K wide
                Gam0 = B @ (jnp.linalg.solve(O, Gk))                                         # (Nq, 2N, 2N)
                A0 = jnp.zeros((Nq, 2 * N, 2 * K), B.dtype); Bm0 = jnp.zeros((Nq, 2 * K, 2 * N), B.dtype)
                def site_d(j, c):
                    zk, d, dd, Gam, A, Bm, wr, nacc = c
                    s = j % K; i = perm[j]; rows = jnp.array([i, N + i])
                    fac = jnp.exp(-2.0 * lk[i] * zk[i]); facd = jnp.exp(-2.0 * lkd[i] * zk[i])
                    Dl = jnp.diag(jnp.stack([d[i] * (fac - 1.0), dd[i] * (facd - 1.0)])).astype(B.dtype)
                    Ar = A[:, rows, :]                                                       # (Nq, 2, 2K)
                    row = Gam[:, rows, :] - Ar @ Bm                                          # (Nq, 2, 2N) current Gam rows
                    col = Gam[:, :, rows] - A @ Bm[:, :, rows]                               # (Nq, 2N, 2) current Gam columns
                    grr = row[:, :, rows]                                                    # (Nq, 2, 2)
                    S = jnp.eye(2, dtype=B.dtype)[None] + Dl[None] @ grr
                    rq = jnp.linalg.det(S)
                    r = jnp.sum(wr * rq) / jnp.sum(wr) * jnp.exp((lk[i] + lkd[i]) * zk[i])
                    acc = us[j] < jnp.abs(r)
                    m = acc.astype(B.dtype)
                    bnew = jnp.linalg.solve(S, Dl[None] @ row)                               # Gam' = Gam - col S^-1 Dl row
                    A = lax.dynamic_update_slice(A, m * col, (0, 0, 2 * s))
                    Bm = lax.dynamic_update_slice(Bm, m * bnew, (0, 2 * s, 0))
                    wn = wr * rq; wn = wn / jnp.max(jnp.abs(wn))
                    def flush(t):
                        G_, A_, B_ = t
                        return G_ - A_ @ B_, jnp.zeros_like(A_), jnp.zeros_like(B_)
                    Gam, A, Bm = lax.cond(s == K - 1, flush, lambda t: t, (Gam, A, Bm))     # fixed schedule (no select under vmap)
                    return (jnp.where(acc, zk.at[i].multiply(-1.0), zk), jnp.where(acc, d.at[i].multiply(fac), d),
                            jnp.where(acc, dd.at[i].multiply(facd), dd), Gam, A, Bm, jnp.where(acc, wn, wr), nacc + acc)
                zk, d, dd, _, _, _, _, nacc = lax.fori_loop(0, N, site_d, (zk, d, dd, Gam0, A0, Bm0, wr, 0))
                Bn = Fq[:, k + 1] @ (jnp.concatenate([d, dd]).astype(B.dtype)[None, :, None] * B)
                if QR:
                    Bn, lb = lax.cond(k % QR == QR - 1, lambda t: (lambda r_: (r_[0], lb + r_[1]))(jax.vmap(cholqr)(t[0])), lambda t: t, (Bn, lb))
                return (Bn, lb), (zk, nacc)
            def site(j, c):
                zk, d, dd, Oi, wr, nacc = c
                i = perm[j]; rows = jnp.array([i, N + i])
                fac = jnp.exp(-2.0 * lk[i] * zk[i]); facd = jnp.exp(-2.0 * lkd[i] * zk[i])
                Dl = jnp.diag(jnp.stack([d[i] * (fac - 1.0), dd[i] * (facd - 1.0)])).astype(B.dtype)
                Bi = B[:, rows, :]                                   # (Nq, 2, N)
                Gi = Gk[:, :, rows]                                  # (Nq, N, 2)
                X = Oi @ Gi                                          # (Nq, N, 2)
                S = jnp.eye(2, dtype=X.dtype)[None] + Dl[None] @ (Bi @ X)
                rq = jnp.linalg.det(S)
                r = jnp.sum(wr * rq) / jnp.sum(wr) * jnp.exp((lk[i] + lkd[i]) * zk[i])
                acc = us[j] < jnp.abs(r)
                Oi_new = Oi - X @ jnp.linalg.solve(S, Dl[None] @ (Bi @ Oi))
                wn = wr * rq; wn = wn / jnp.max(jnp.abs(wn))
                return (jnp.where(acc, zk.at[i].multiply(-1.0), zk), jnp.where(acc, d.at[i].multiply(fac), d),
                        jnp.where(acc, dd.at[i].multiply(facd), dd), jnp.where(acc, Oi_new, Oi), jnp.where(acc, wn, wr), nacc + acc)
            zk, d, dd, _, _, nacc = lax.fori_loop(0, N, site, (zk, d, dd, Oinv, wr, 0))
            Bn = Fq[:, k + 1] @ (jnp.concatenate([d, dd]).astype(B.dtype)[None, :, None] * B)
            if QR:
                Bn, lb = lax.cond(k % QR == QR - 1, lambda t: (lambda r_: (r_[0], lb + r_[1]))(jax.vmap(cholqr)(t[0])), lambda t: t, (Bn, lb))
            return (Bn, lb), (zk, nacc)
        _, (znew, naccs) = lax.scan(layer, (B0, lb0), (jnp.arange(2 * L), keys, Gall, lgall, pkeys))
        return jnp.stack([znew[L:][::-1], znew[:L]]), jnp.sum(naccs) / (2 * L * N)

    @jax.jit
    def sweep(key, params, xs):
        E = _E(params); L = E.shape[0] - 1; Ns2 = E.shape[1]; Ns = Ns2 // 2
        F = jnp.stack([E[0]] + [E[k] for k in range(1, L)] + [E[L] @ E[L]] + [E[2 * L - k] for k in range(L + 1, 2 * L)] + [E[0]])
        dq = jnp.concatenate([jnp.exp(1j * phis)[:, None] * jnp.ones((1, Ns)), jnp.exp(-1j * phis)[:, None] * jnp.ones((1, Ns))], axis=1).astype(E.dtype)
        FL = jax.vmap(lambda v: E[L] @ (v[:, None] * E[L]))(dq)                              # (Nq, 2N, 2N)
        Fq = jnp.broadcast_to(F[None], (Nq,) + F.shape).at[:, L].set(FL)
        n = xs.shape[0]; ch = min(cchunk, n)
        key, pkey = jax.random.split(key)
        keys = jax.random.split(key, n).reshape(n // ch, ch, -1)
        xo, acc = lax.map(lambda kx: jax.vmap(one_chain, in_axes=(0, None, None, 0, None))(kx[0], params, Fq, kx[1], pkey),
                          (keys, xs.reshape(n // ch, ch, *xs.shape[1:])))
        return xo.reshape(xs.shape), acc.mean()
    return sweep


def make_rho_local_n(dh0, d2h0, proj=None, sectors=None):
    """Nambu version of vafqmc_rho.make_rho_local: X = l' J_L + J_L' at A = 0 (l = log w, projected if proj = (N0, Nq)),
    J_L = sum dh M_uu^T + tr dh - sum dh M_dd (physical current, down spins as holes). dp = build.dA(theta, ddir, m).
    sectors = (list of N, Nq, h, U): both measurements from one sample. Returns F (1 + number of N, 5) = w_c / |w| * (1, J, l', l' J + J', E) for the
    channels c = unprojected (phase point 0), N_1, N_2, ... (w_N = 1/Nq sum_q e^{i phi_q (Ns - N)} w_q is linear in the phase points, so all N cost the same)."""
    dh0 = jnp.asarray(dh0); d2h0 = jnp.asarray(d2h0); Ns = dh0.shape[0]

    def lin(p0, dp, A):
        T = 0.5 * (p0["T"] + jnp.swapaxes(p0["T"], -1, -2)) + 0.5j * (p0["Ti"] - jnp.swapaxes(p0["Ti"], -1, -2)) + A * dp["T"]
        phi = p0["phi"] + 1j * p0["phi_i"] + A * dp["phi"]
        q = {"T": jnp.real(T), "Ti": jnp.imag(T), "a": p0["a"], "phi": jnp.real(phi), "phi_i": jnp.imag(phi)}
        if "a_d" in p0: q["a_d"] = p0["a_d"]
        return q

    def jl(M, hA):
        return jnp.sum(hA * M[:Ns, :Ns].T) + jnp.trace(hA) - jnp.sum(hA * M[Ns:, Ns:])

    def rl(p0, dp, xx):
        def f(A):
            p = lin(p0, dp, A)
            R, lr, sr = propagate(p, xx[1]); Lm, ll, sl = propagate(p, xx[0])
            Lh = Lm.conj().T; hA = (dh0 + A * d2h0).astype(R.dtype)
            if proj is None:
                O = Lh @ R; ph, ld = jnp.linalg.slogdet(O)
                return ld + jnp.log(ph) + lr + ll + sr + sl, jl(R @ jnp.linalg.solve(O, Lh), hA)
            N0, Nq = proj; phis = jnp.pi * jnp.arange(Nq) / Nq
            def one(phi):
                dq = jnp.concatenate([jnp.full((Ns,), jnp.exp(1j * phi)), jnp.full((Ns,), jnp.exp(-1j * phi))]).astype(R.dtype)
                Rq = dq[:, None] * R; O = Lh @ Rq; ph, ld = jnp.linalg.slogdet(O)
                return ld + jnp.log(ph) + 1j * phi * (Ns - N0), jl(Rq @ jnp.linalg.solve(O, Lh), hA)
            lwq, Jq = jax.vmap(one)(phis)
            mx = jnp.max(jnp.real(lwq)); wq = jnp.exp(lwq - lax.stop_gradient(mx)); W = jnp.sum(wq)
            return jnp.log(W) + lax.stop_gradient(mx) + lr + ll + sr + sl, jnp.sum(wq * Jq) / W
        A0 = jnp.zeros((), jnp.real(p0["T"]).dtype)
        (ell, J), (dl, dJ) = jax.jvp(f, (A0,), (jnp.ones_like(A0),))
        return dl * J + dJ, J, dl
    if sectors is None: return rl

    Nl, Nq, h, U = sectors; h = jnp.asarray(h); phis = np.pi * np.arange(Nq) / Nq
    F = np.concatenate([(np.arange(Nq) == 0)[None], np.exp(1j * phis[None] * (Ns - np.asarray(Nl)[:, None])) / Nq])      # channels x phase points

    def rs(p0, dp, xx):
        def f(A):
            p = lin(p0, dp, A); R, lr, sr = propagate(p, xx[1]); Lm, ll, sl = propagate(p, xx[0]); Lh = Lm.conj().T; hA = (dh0 + A * d2h0).astype(R.dtype)
            def one(phi):
                dq = jnp.concatenate([jnp.full((Ns,), jnp.exp(1j * phi)), jnp.full((Ns,), jnp.exp(-1j * phi))]).astype(R.dtype)
                Rq = dq[:, None] * R; O = Lh @ Rq; ph, ld = jnp.linalg.slogdet(O); M = Rq @ jnp.linalg.solve(O, Lh)
                nu, nd = jnp.diag(M[:Ns, :Ns]), jnp.diag(M[Ns:, Ns:]); e = jl(M, h.astype(R.dtype)) + U * jnp.sum(nu - (nu * nd - jnp.diag(M[Ns:, :Ns]) * jnp.diag(M[:Ns, Ns:])))
                return ld + jnp.log(ph) + lr + ll + sr + sl, jl(M, hA), e
            return jax.vmap(one)(jnp.asarray(phis, A.dtype))
        A0 = jnp.zeros((), jnp.real(p0["T"]).dtype)
        (l, J, e), (dl, dJ, _) = jax.jvp(f, (A0,), (jnp.ones_like(A0),))
        l, J, e, dl, dJ = (t.astype(jnp.complex128) for t in (l, J, e, dl, dJ)); w = jnp.exp(l - jnp.real(l[0]))
        return jnp.asarray(F) @ (w[:, None] * jnp.stack([jnp.ones_like(J), J, dl, dl * J + dJ, e], 1))
    return rs


def make_rho_factor_n(h0, dh0, d2h0, U):
    """Nambu version of vafqmc_rho.make_rho_factor (unprojected states at PBC/APBC boundaries): H(A) but T(g A), phi(g A), pairing term fixed. The particle number may change with g at second
    order, so the energy to be minimised is H - mu N with mu = dE/dN. Returns rl(p0, dp, xx) -> (X, J, l', D, Y1, Y2, YN, NL): K = <D>, b = <X> - <D>,
    H = <Y1> - mu <YN> - (<E> - mu <N>) <Y2>. Exact test: test_rho_factor_n.py.
    At a general twist <J>, <l'> and the first derivatives E' = <E1> - <E> <l'> (last two outputs: E1, N1) do not vanish: b = <X - D> - <J> <l'>, H has the additional term -2 <l'> (E' - mu N');
    K - b^2 / H is then the curvature after minimising over the twist of the state."""
    h0, dh0, d2h0 = map(jnp.asarray, (h0, dh0, d2h0)); Ns = h0.shape[0]

    def rl(p0, dp, xx):
        def f(A):
            T = 0.5 * (p0["T"] + jnp.swapaxes(p0["T"], -1, -2)) + 0.5j * (p0["Ti"] - jnp.swapaxes(p0["Ti"], -1, -2)) + A * dp["T"]; phi = p0["phi"] + 1j * p0["phi_i"] + A * dp["phi"]
            p = {"T": jnp.real(T), "Ti": jnp.imag(T), "a": p0["a"], "phi": jnp.real(phi), "phi_i": jnp.imag(phi)}
            if "a_d" in p0: p["a_d"] = p0["a_d"]
            R, lr, sr = propagate(p, xx[1]); Lm, ll, sl = propagate(p, xx[0]); Lh = Lm.conj().T; O = Lh @ R; ph, ld = jnp.linalg.slogdet(O); M = R @ jnp.linalg.solve(O, Lh)
            ex = lambda h: (lambda h: jnp.sum(h * M[:Ns, :Ns].T) + jnp.trace(h) - jnp.sum(h * M[Ns:, Ns:]))(h.astype(M.dtype)); nu, nd = jnp.diag(M[:Ns, :Ns]), jnp.diag(M[Ns:, Ns:])
            e = ex(h0) + U * jnp.sum(nu - (nu * nd - jnp.diag(M[Ns:, :Ns]) * jnp.diag(M[:Ns, Ns:])))
            return jnp.stack([ld + jnp.log(ph) + lr + ll + sr + sl, e, ex(dh0), ex(d2h0), jnp.sum(nu) + Ns - jnp.sum(nd)])
        A0 = jnp.zeros((), jnp.real(p0["T"]).dtype); o = jnp.ones_like(A0); d1 = lambda A: jax.jvp(f, (A,), (o,))
        (v, v1), (_, v2) = jax.jvp(d1, (A0,), (o,))
        v, v1, v2 = (t.astype(jnp.complex128) for t in (v, v1, v2)); q = v2[0] + v1[0] ** 2; y = lambda i: q * v[i] + 2 * v1[0] * v1[i] + v2[i]
        return v1[0] * v[2] + v1[2] + v[3], v[2], v1[0], v[3], y(1), q, y(4), v[4], v1[0] * v[1] + v1[1], v1[0] * v[4] + v1[4]
    return rl


def make_rho_factors_n(h0, dh0, d2h0, U, groups):
    """make_rho_factor_n with several factors: groups (m, n + 1) are the weights of the kinetic steps, T_j(g) = T_j + A sum_k g_k groups[k, j] dT_j, phi(g) = phi + A g_0 dphi (all groups together with
    g = 1: the state follows the Peierls phase). A field early in the projection acts mainly on the low excitations, a late one on all of them.
    Returns rl(p0, dp, xx) -> flat array (X, J, l', D, NL, then b_k (m), then for every pair k <= l: Y1, Y2, YN), complex, X, J, l' for all groups together; evaluation: fac2_ana.py."""
    h0, dh0, d2h0 = map(jnp.asarray, (h0, dh0, d2h0)); Ns = h0.shape[0]; G = np.asarray(groups, float); m = G.shape[0]

    def rl(p0, dp, xx):
        Gj = jnp.asarray(G, jnp.real(p0["T"]).dtype)
        def f(g):
            T = 0.5 * (p0["T"] + jnp.swapaxes(p0["T"], -1, -2)) + 0.5j * (p0["Ti"] - jnp.swapaxes(p0["Ti"], -1, -2)) + (g @ Gj)[:, None, None] * dp["T"]; phi = p0["phi"] + 1j * p0["phi_i"] + g[0] * dp["phi"]
            p = {"T": jnp.real(T), "Ti": jnp.imag(T), "a": p0["a"], "phi": jnp.real(phi), "phi_i": jnp.imag(phi)}
            if "a_d" in p0: p["a_d"] = p0["a_d"]
            R, lr, sr = propagate(p, xx[1]); Lm, ll, sl = propagate(p, xx[0]); Lh = Lm.conj().T; O = Lh @ R; ph, ld = jnp.linalg.slogdet(O); M = R @ jnp.linalg.solve(O, Lh)
            ex = lambda h: (lambda h: jnp.sum(h * M[:Ns, :Ns].T) + jnp.trace(h) - jnp.sum(h * M[Ns:, Ns:]))(h.astype(M.dtype)); nu, nd = jnp.diag(M[:Ns, :Ns]), jnp.diag(M[Ns:, Ns:])
            e = ex(h0) + U * jnp.sum(nu - (nu * nd - jnp.diag(M[Ns:, :Ns]) * jnp.diag(M[:Ns, Ns:])))
            return jnp.stack([ld + jnp.log(ph) + lr + ll + sr + sl, e, ex(dh0), ex(d2h0), jnp.sum(nu) + Ns - jnp.sum(nd)])
        z = jnp.zeros(m, jnp.real(p0["T"]).dtype); I = jnp.eye(m, dtype=z.dtype); pr = [(k, l) for k in range(m) for l in range(k, m)]
        def second(ek, el): return jax.jvp(lambda g: jax.jvp(f, (g,), (ek,)), (z,), (el,))   # ((v, v_k), (v_l, v_kl))
        o = [second(I[k], I[l]) for k, l in pr]; c = lambda t: t.astype(jnp.complex128); v = c(o[0][0][0]); d1 = {k: c(o[pr.index((k, k))][0][1]) for k in range(m)}; bk = [d1[k][0] * v[2] + d1[k][2] for k in range(m)]; out = [sum(bk) + v[3], v[2], sum(d1[k][0] for k in range(m)), v[3], v[4]] + bk
        for (k, l), t in zip(pr, o):
            v2 = c(t[1][1]); q = v2[0] + d1[k][0] * d1[l][0]; y = lambda i: q * v[i] + d1[k][0] * d1[l][i] + d1[l][0] * d1[k][i] + v2[i]; out += [y(1), q, y(4)]
        return jnp.stack(out)
    return rl

