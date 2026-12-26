"""Stiffness d<J>/dA at fixed parameters without a twisted run (VAFQMC, Sorella mean-field ansatz). Canonical: make_rho_local
(A = 0); Nambu: vafqmc_nambu.make_rho_local_n (any base twist, then with the persistent-current term below). hop_derivs gives
dh/dA, d2h/dA2 (also at a base twist, also transversally modulated modes m -> rho_T(q)). What it measures: the local curvature
(Drude-like, upper bound for D_s); the transverse modes measure the Meissner part (notes/tutorial_vafqmc.md, section 7).

rho_slope(A) = <J>_A / (4 N A) with the current J = dH/dA is what the twisted runs measure. Its A -> 0 limit at
FIXED parameters theta0 is
    rho_a = d<J>_A/dA |_{A=0} / (4 N),
and because the optimal parameters are even in A (theta(A) = theta0 + O(A^2), real parameters, E(A) = E(-A)) the re-optimisation
under the twist does not contribute at this order.

Estimator. <J>_A = Re sum r J_L / Re sum r with r = w_A(x) / |w_0(x)| (configurations x sampled at A = 0, real). With
l = log w_A (complex) and J_L(A) = tr(dh_A M_A):
    d<J>/dA = Re< s (l' J_L + J_L') > / Re< s >  -  <J>_0 Re< s l' > / Re< s >,
and at A = 0 both J_L and l' are purely imaginary per configuration (time reversal), so <J>_0 = 0 and only the first term remains.
l' and J_L' come from one forward-mode jvp in A through the propagation; the parameters enter linearly in A
(T(A) = T + A dT, phi(A) = phi + A dphi from build.dA), which gives the exact first derivative.
"""
import numpy as np
import jax, jax.numpy as jnp
from vafqmc import hopping, propagate, get_T, get_phis


def mod_matrix(Lx, Ly, tp, tpp, apbcx=False, apbcy=False, ddir="x", m=0):
    """Transverse modulation f[j, i] = cos(2 pi m r_perp(bond midpoint) / L_perp) for the bonds of hopping(tp, tpp):
    vector potential A_ddir(r_perp) = A cos(q r_perp), q = 2 pi m / L_perp, r_perp = y for ddir x, x for ddir y (m = 0: f = 1, uniform)."""
    h0 = hopping(Lx, Ly, tp, tpp, apbcx=apbcx, apbcy=apbcy)
    if m == 0: return np.ones_like(h0)
    perp = "y" if ddir == "x" else "x"; Lp = Ly if ddir == "x" else Lx
    dhp = hopping(Lx, Ly, tp, tpp, apbcx=apbcx, apbcy=apbcy, deriv=True, ddir=perp)
    nz = np.abs(h0) > 0
    DP = np.where(nz, np.imag(dhp / np.where(nz, h0, 1.0)), 0.0)        # bond displacement along perp, element [j, i]: i -> j
    N = Lx * Ly; rp = (np.arange(N) // Lx) if ddir == "x" else (np.arange(N) % Lx)
    return np.cos(2 * np.pi * m * (rp[None, :] + DP / 2.0) / Lp)


def hop_derivs(Lx, Ly, tp, tpp, apbcx=False, apbcy=False, ddir="x", m=0, A=0.0, Ay=0.0):
    """Physical hopping h0, dh/dA and d2h/dA2 at the base twist (A, Ay) (uniform gauge; A = Ay = 0: real h0) for an additional twist
    along ddir, transversally modulated with mode m (A_ddir(r_perp) = A cos(2 pi m r_perp / L_perp); m = 0: uniform, checked against hopping)."""
    h0 = hopping(Lx, Ly, tp, tpp, apbcx=apbcx, apbcy=apbcy, A=A, Ay=Ay)
    dh0 = hopping(Lx, Ly, tp, tpp, apbcx=apbcx, apbcy=apbcy, deriv=True, ddir=ddir, A=A, Ay=Ay)
    nz = np.abs(h0) > 0
    DX = np.where(nz, np.imag(dh0 / np.where(nz, h0, 1.0)), 0.0)        # bond displacement along ddir (antisymmetric)
    d2h0 = -(DX ** 2) * h0
    d = 1e-3; tw = {"A": A + d, "Ay": Ay} if ddir == "x" else {"A": A, "Ay": Ay + d}
    if tpp and 4 in (Lx, Ly):   # +2 and -2 along the axis reach the same site: no unique bond displacement, second derivative by central differences (uniform mode only)
        assert m == 0, "transverse modes: not for t'' on clusters of length 4"
        tm = {"A": A - d, "Ay": Ay} if ddir == "x" else {"A": A, "Ay": Ay - d}; h2 = lambda t: hopping(Lx, Ly, tp, tpp, apbcx=apbcx, apbcy=apbcy, **t)
        d2h0 = (h2(tw) - 2 * h0 + h2(tm)) / d ** 2
    hd = hopping(Lx, Ly, tp, tpp, apbcx=apbcx, apbcy=apbcy, **tw)
    err = np.max(np.abs(hd - (h0 + d * dh0 + 0.5 * d * d * d2h0)))
    assert err < 1e-7, f"hop_derivs: hopping(A) not reproduced ({err:.2e}); bonds that map onto the same site pair?"
    if m:
        f = mod_matrix(Lx, Ly, tp, tpp, apbcx, apbcy, ddir, m)
        dh0 = dh0 * f; d2h0 = d2h0 * f ** 2
    return h0, dh0, d2h0


def make_rho_local(dh0, d2h0):
    """Returns rl(p0, dp, xx) -> X = l' J_L + J_L' at A = 0 for one configuration pair xx = (bra x', ket x).
    p0: builder output at A = 0 (real T, phi), dp: build.dA(theta, ddir) (complex, same dtype family as p0)."""
    dh0 = jnp.asarray(dh0); d2h0 = jnp.asarray(d2h0)

    def lin_params(p0, dp, A):
        T = get_T(p0) + A * dp["T"]
        pu, pd = get_phis(p0)
        pu = pu + A * dp["phi_up"]; pd = pd + A * dp["phi_dn"]
        return {"T": jnp.real(T), "Ti": jnp.imag(T), "a": p0["a"], "phi_up": jnp.real(pu), "phi_up_i": jnp.imag(pu),
                "phi_dn": jnp.real(pd), "phi_dn_i": jnp.imag(pd)}

    def rl(p0, dp, xx):
        def f(A):
            p = lin_params(p0, dp, A)
            Rk = propagate(p, xx[1]); Lb = propagate(p, xx[0])
            ell = 0.0; Ms = []
            for (R, lr, _), (Lm, ll, _) in zip(Rk, Lb):
                Lh = Lm.conj().T; O = Lh @ R
                sg, ld = jnp.linalg.slogdet(O)
                ell = ell + ld + lr + ll + jnp.log(sg)
                Ms.append(R @ jnp.linalg.solve(O, Lh))
            hA = (dh0 + A * d2h0).astype(Ms[0].dtype)
            J = jnp.sum(hA * Ms[0].T) + jnp.sum(hA * Ms[1].T)
            return ell, J
        A0 = jnp.zeros((), jnp.real(p0["T"]).dtype)
        (ell, J), (dl, dJ) = jax.jvp(f, (A0,), (jnp.ones_like(A0),))
        return dl * J + dJ, J, dl
    return rl


def make_rho_factor(h0, dh0, d2h0, U):
    """Best response with one common factor g on the field that the state sees (A = 0, canonical --mf states): H(A) but T(g A), phi(g A). The energy is
    E0 + A^2/2 (K + 2 g b + g^2 H) with K = <d2h/dA2>, b = d<J>/dg, H = d2E/dg2, so rho(g) = (K + 2 g b + g^2 H) / 4N; rho_a = (K + b) / 4N, best g = -b/H with rho = (K - b^2/H) / 4N.
    Returns rl(p0, dp, xx) -> (X, J, l', D, Y1, Y2) with K = <D>, b = <X> - <D>, H = <Y1> - E <Y2> (<...> = Re sum s ... / Re sum s). Exact test: test_field_response.py."""
    h0, dh0, d2h0 = map(jnp.asarray, (h0, dh0, d2h0))

    def rl(p0, dp, xx):
        def f(A):
            pu, pd = get_phis(p0); T = get_T(p0) + A * dp["T"]; pu = pu + A * dp["phi_up"]; pd = pd + A * dp["phi_dn"]
            p = {"T": jnp.real(T), "Ti": jnp.imag(T), "a": p0["a"], "phi_up": jnp.real(pu), "phi_up_i": jnp.imag(pu), "phi_dn": jnp.real(pd), "phi_dn_i": jnp.imag(pd)}
            ell = 0.0; Ms = []
            for (R, lr, _), (Lm, ll, _) in zip(propagate(p, xx[1]), propagate(p, xx[0])):
                Lh = Lm.conj().T; O = Lh @ R; sg, ld = jnp.linalg.slogdet(O); ell = ell + ld + lr + ll + jnp.log(sg); Ms.append(R @ jnp.linalg.solve(O, Lh))
            ex = lambda h: jnp.sum(h.astype(Ms[0].dtype) * Ms[0].T) + jnp.sum(h.astype(Ms[0].dtype) * Ms[1].T)
            return jnp.stack([ell, ex(h0) + U * jnp.sum(jnp.diagonal(Ms[0]) * jnp.diagonal(Ms[1])), ex(dh0), ex(d2h0)])
        A0 = jnp.zeros((), jnp.real(p0["T"]).dtype); o = jnp.ones_like(A0); d1 = lambda A: jax.jvp(f, (A,), (o,))
        (v, v1), (_, v2) = jax.jvp(d1, (A0,), (o,))
        v, v1, v2 = (t.astype(jnp.complex128) for t in (v, v1, v2)); q = v2[0] + v1[0] ** 2
        return v1[0] * v[2] + v1[2] + v[3], v[2], v1[0], v[3], q * v[1] + 2 * v1[0] * v1[1] + v2[1], q
    return rl


def make_rho_factors(h0, dh0, d2h0, U, groups):
    """Canonical version of vafqmc_nambu.make_rho_factors_n (several factors: field in the kinetic steps weighted with groups (m, n + 1), phi with the first group). Same output layout
    (X, J, l', D, 0, b_k, then for every pair k <= l: Y1, Y2, 0), evaluation fac2_ana.py. Exact test: test_rho_factors.py."""
    h0, dh0, d2h0 = map(jnp.asarray, (h0, dh0, d2h0)); G = np.asarray(groups, float); m = G.shape[0]

    def rl(p0, dp, xx):
        Gj = jnp.asarray(G, jnp.real(p0["T"]).dtype)
        def f(g):
            pu, pd = get_phis(p0); T = get_T(p0) + (g @ Gj)[:, None, None, None] * dp["T"]; pu = pu + g[0] * dp["phi_up"]; pd = pd + g[0] * dp["phi_dn"]
            p = {"T": jnp.real(T), "Ti": jnp.imag(T), "a": p0["a"], "phi_up": jnp.real(pu), "phi_up_i": jnp.imag(pu), "phi_dn": jnp.real(pd), "phi_dn_i": jnp.imag(pd)}
            ell = 0.0; Ms = []
            for (R, lr, _), (Lm, ll, _) in zip(propagate(p, xx[1]), propagate(p, xx[0])):
                Lh = Lm.conj().T; O = Lh @ R; sg, ld = jnp.linalg.slogdet(O); ell = ell + ld + lr + ll + jnp.log(sg); Ms.append(R @ jnp.linalg.solve(O, Lh))
            ex = lambda h: jnp.sum(h.astype(Ms[0].dtype) * Ms[0].T) + jnp.sum(h.astype(Ms[0].dtype) * Ms[1].T)
            return jnp.stack([ell, ex(h0) + U * jnp.sum(jnp.diagonal(Ms[0]) * jnp.diagonal(Ms[1])), ex(dh0), ex(d2h0)])
        z = jnp.zeros(m, jnp.real(p0["T"]).dtype); I = jnp.eye(m, dtype=z.dtype); pr = [(k, l) for k in range(m) for l in range(k, m)]; c = lambda t: t.astype(jnp.complex128)
        o = [jax.jvp(lambda g: jax.jvp(f, (g,), (I[k],)), (z,), (I[l],)) for k, l in pr]; v = c(o[0][0][0]); d1 = {k: c(o[pr.index((k, k))][0][1]) for k in range(m)}; b = [d1[k][0] * v[2] + d1[k][2] for k in range(m)]
        out = [sum(b) + v[3], v[2], sum(d1[k][0] for k in range(m)), v[3], 0 * v[3]] + b
        for (k, l), t in zip(pr, o):
            v2 = c(t[1][1]); q = v2[0] + d1[k][0] * d1[l][0]; out += [q * v[1] + d1[k][0] * d1[l][1] + d1[l][0] * d1[k][1] + v2[1], q, 0 * q]
        return jnp.stack(out)
    return rl
