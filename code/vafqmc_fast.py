"""Fused gradient + SR statistics for vafqmc_par.py (default gradient path since 17.12.2026; VAFQMC_FUSED=0 switches it off).
Canonical (make_eloc_E) and number-projected Nambu path (make_eloc_E_n_proj, local_proj: reweighting from the unprojected
sampling weight, or rw = 1 with --psample).

Original per batch: lws (1 forward), parts (1 forward), jacrev of parts (1 forward + remat forward + 3 backward passes, one per
output A, B, C), O_stats (1 forward + 1 backward per sample, the backward running per sample through expm(-T) (Pade + 16
squarings, all branches executed under vmap) and through the builder (eigh) to theta).

Fused: E = expm(-T), phi, a are computed once per iteration ("dense" d0) together with their Jacobian J = d dense / d theta
(jacfwd, P = 12-40 columns). Per sample: 1 forward of E_L, 2 backward passes to the dense parameters (cotangent of log|w| and of
Re(E_L s)), contracted with J:  O_i = J^T dlog|w_i|/d dense,  sum_i J^T dRe(E_L,i s_i)/d dense.
Then (rw = 1 at the sampling parameters):  A = sum Re(E_L s), B = sum Re(s), C = n,
gA = J^T sum dRe(E_L s) + sum Re(E_L s) O_i,  gB = sum Re(s) O_i (+ J^T sum dRe(s) with twist),  gC = sum O_i,
Osum = sum O_i, OO = sum O_i O_i^T  (same quantities as batch_grad + O_stats)."""
import jax, jax.numpy as jnp
from jax import lax
from jax.sharding import PartitionSpec as P
from vafqmc import get_T, get_phis, cholqr, QR, field_lw


def dense_of(p):
    """dense parameters (after cast) -> E = expm(-T) (real/imag parts as separate real arrays), a, phi."""
    E = jax.vmap(jax.vmap(jax.scipy.linalg.expm))(-get_T(p))
    d = {"a": p["a"], "phi_up": p["phi_up"], "phi_dn": p["phi_dn"]}
    if "K" in p: d["K"] = p["K"]
    if jnp.iscomplexobj(E):
        d.update(E=jnp.real(E), Ei=jnp.imag(E), phi_up_i=p["phi_up_i"], phi_dn_i=p["phi_dn_i"])
    else:
        d["E"] = E
    return d


def propagate_E(d, x):
    """vafqmc.propagate with E precomputed (identical arithmetic otherwise)."""
    E = d["E"] + 1j * d["Ei"] if "Ei" in d else d["E"]
    a = d["a"]
    Ls = a.shape[0]
    out = []
    for si, (s, phi) in enumerate(zip((1.0, -1.0), get_phis(d))):
        R = E[0, si] @ phi
        if not QR:
            def body(R, inp):
                El, al, xl = inp
                return El @ (jnp.exp(s * al * xl)[:, None] * R), None
            R, _ = lax.scan(body, R, (E[1:, si], a, x))
            out.append((R, 0.0, 1.0))
        else:
            k = QR if Ls % QR == 0 else 1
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
            out.append((R, la, 1.0))
    if "K" in d: R, la, ph = out[0]; out[0] = (R, la + field_lw(d, x), ph)
    return out


def make_eloc_E(h, U):
    h = jnp.array(h)
    def eloc_E(d, xx):
        Rk = propagate_E(d, xx[1]); Lb = propagate_E(d, xx[0])
        sign, logw, Ms = 1.0, 0.0, []
        for (R, lr, pr), (Lm, ll, pl) in zip(Rk, Lb):
            Lh = Lm.conj().T
            O = Lh @ R
            sg, ld = jnp.linalg.slogdet(O)
            sign = sign * sg * pr * jnp.conj(pl); logw = logw + ld + lr + ll
            Ms.append(R @ jnp.linalg.solve(O, Lh))
        Mu, Md = Ms
        ekin = jnp.sum(h * Mu.T) + jnp.sum(h * Md.T)
        epot = U * jnp.sum(jnp.diag(Mu) * jnp.diag(Md))
        return ekin + epot, sign, logw
    return eloc_E


# ---- Nambu (BCS) variants, identical arithmetic to vafqmc_nambu.propagate / make_funcs.eloc_gc ----
def dense_of_n(p):
    T = 0.5 * (p["T"] + jnp.swapaxes(p["T"], -1, -2)) + 0.5j * (p["Ti"] - jnp.swapaxes(p["Ti"], -1, -2))
    E = jax.vmap(jax.scipy.linalg.expm)(-T)                                    # (n+1, 2N, 2N)
    d = {"E": jnp.real(E), "Ei": jnp.imag(E), "a": p["a"], "a_d": p.get("a_d", p["a"]), "phi": p["phi"], "phi_i": p["phi_i"]}
    return dict(d, K=p["K"]) if "K" in p else d


def propagate_E_n(d, x):
    E = d["E"] + 1j * d["Ei"]; a = d["a"]; ad = d["a_d"]
    R = E[0] @ (d["phi"] + 1j * d["phi_i"])
    def body(c, inp):
        R, la = c
        El, al, adl, xl = inp
        R = El @ (jnp.concatenate([jnp.exp(al * xl), jnp.exp(adl * xl)])[:, None] * R)
        if QR:
            Q, l = cholqr(R); return (Q, la + l), None
        return (R, la), None
    (R, la), _ = lax.scan(body, (R, 0.0), (E[1:], a, ad, x))
    return R, la, -jnp.sum(0.5 * (a + ad) * x) + field_lw(d, x)


def make_eloc_E_n(h):
    """local H - mu N (mu = d['mu'], a non-variational leaf, so it can change between iterations without recompiling), plus N_L."""
    h = jnp.asarray(h); N = h.shape[0]; trh = jnp.trace(h)
    def eloc_E(d, xx):
        R, lr, sr = propagate_E_n(d, xx[1]); Lm, ll, sl = propagate_E_n(d, xx[0])
        Lh = Lm.conj().T; O = Lh @ R
        ph, ld = jnp.linalg.slogdet(O)
        M = R @ jnp.linalg.solve(O, Lh)
        Mu, Md, Mud, Mdu = M[:N, :N], M[N:, N:], M[:N, N:], M[N:, :N]
        nu, nd_ = jnp.diag(Mu), jnp.diag(Md)
        nl = jnp.sum(nu) + N - jnp.sum(nd_)
        e = jnp.sum(h * Mu.T) + trh - jnp.sum(h * Md) + d["U"] * jnp.sum(nu - (nu * nd_ - jnp.diag(Mdu) * jnp.diag(Mud)))
        return e - d["mu"] * nl, ph, ld + lr + ll + sr + sl, nl
    return eloc_E


def make_eloc_E_n_proj(h, N0, Nq, psample=False):
    """Number-projected Nambu local energy on the dense parameters: returns (E_L of H, phase of w_proj, log|w_proj|, log|w_unproj|).
    Same projection as vafqmc_nambu.make_proj (half grid phi_q = pi q / Nq, only even N); the unprojected weight (sampling) is the
    phi = 0 term."""
    h = jnp.asarray(h); Ns = h.shape[0]; trh = jnp.trace(h)
    phis = jnp.pi * jnp.arange(Nq) / Nq
    def energy(M, U):
        Mu, Md, Mud, Mdu = M[:Ns, :Ns], M[Ns:, Ns:], M[:Ns, Ns:], M[Ns:, :Ns]
        nu, nd_ = jnp.diag(Mu), jnp.diag(Md)
        return jnp.sum(h * Mu.T) + trh - jnp.sum(h * Md) + U * jnp.sum(nu - (nu * nd_ - jnp.diag(Mdu) * jnp.diag(Mud)))
    def eloc(d, xx):
        R, lr, sr = propagate_E_n(d, xx[1]); Lm, ll, sl = propagate_E_n(d, xx[0])
        Lh = Lm.conj().T; rest = lr + ll + sr + sl
        def one(phi):
            dq = jnp.concatenate([jnp.full((Ns,), jnp.exp(1j * phi)), jnp.full((Ns,), jnp.exp(-1j * phi))]).astype(R.dtype)
            Rq = dq[:, None] * R; O = Lh @ Rq
            ph, ld = jnp.linalg.slogdet(O)
            return energy(Rq @ jnp.linalg.solve(O, Lh), d["U"]), ld + jnp.log(ph) + 1j * phi * (Ns - N0), ld
        eq, lwq, ld0 = jax.vmap(one)(phis)
        mx = jnp.max(jnp.real(lwq)); wq = jnp.exp(lwq - lax.stop_gradient(mx)); W = jnp.sum(wq)
        E = jnp.sum(wq * eq) / W
        lwp = jnp.real(lax.stop_gradient(mx) + jnp.log(jnp.abs(W)) - jnp.log(Nq) + rest)
        return E, W / jnp.abs(W), lwp, (lwp if psample else jnp.real(ld0[0] + rest))   # psample: sampled with |w_proj| -> rw = 1 (value), d rw = d log|w_proj|
    return eloc


def make_fused(S=None, *, cast=None, Bld=None, unrav=None, mesh=None, chunk=None, h=None, U=None, nambu=False, proj=None):
    """nambu=True: BCS state (vafqmc_nambu), objective <H - mu N>; prep(flat, mu) takes the current physical mu;
    fused additionally returns sum Re(N_L s) (for the mu feedback)."""
    if S is not None:
        cast, Bld, unrav, mesh, chunk, h, U = S["cast"], S["Bld"], S["unrav"], S["mesh"], S["chunk"], S["h"], S["U"]
    if nambu and proj:
        eloc_p = make_eloc_E_n_proj(h, proj[0], proj[1], proj[2] if len(proj) > 2 else False)
        dflat = lambda flat: dense_of_n(cast(Bld(unrav(flat))))
        eloc_E = None
    elif nambu:
        eloc_n = make_eloc_E_n(h)
        eloc_E = lambda d, x: eloc_n(d, x)
        dflat = lambda flat: dense_of_n(cast(Bld(unrav(flat))))
    else:
        e0 = make_eloc_E(h, U)
        eloc_E = lambda d, x: e0(d, x) + (jnp.zeros(()),)
        dflat = lambda flat: dense_of(cast(Bld(unrav(flat))))
    HI = lax.Precision.HIGHEST

    @jax.jit
    def prep(flat, mu=0.0):   # once per iteration (theta fixed during the nsub batches)
        d, J = dflat(flat), jax.jacfwd(dflat)(flat)   # J leaves: (*leaf_shape, P)
        if nambu:   # non-variational leaves: zero Jacobian columns
            dt = d["a"].dtype
            d = dict(d, mu=jnp.asarray(mu, dt), U=jnp.asarray(U, dt))
            J = dict(J, mu=jnp.zeros((flat.size,), dt), U=jnp.zeros((flat.size,), dt))
        return d, J

    def contract(g, J, batched):   # g leaves (b, *shape) or (*shape); J leaves (*shape, P) -> (b, P) or (P,)
        gl, Jl = jax.tree_util.tree_leaves(g), jax.tree_util.tree_leaves(J)
        if batched:
            return sum(jnp.dot(a.reshape(a.shape[0], -1), j.reshape(-1, j.shape[-1]), precision=HI) for a, j in zip(gl, Jl))
        return sum(jnp.dot(a.reshape(-1), j.reshape(-1, j.shape[-1]), precision=HI) for a, j in zip(gl, Jl))

    def local(d0, J, xs):
        n = xs.shape[0]; ch = min(chunk, n)
        def per_sample(x):
            def f(d):
                el, sg, lw, nl = eloc_E(d, x)
                outs = (lw, jnp.real(el * sg)) + ((jnp.real(sg),) if jnp.iscomplexobj(sg) else ())
                return outs, (el, sg, lw, nl)
            outs, pull, (el, sg, lw, nl) = jax.vjp(f, d0, has_aux=True)
            cts = [tuple(jnp.ones_like(lw) if i == j else jnp.zeros_like(lw) for i in range(len(outs))) for j in range(len(outs))]
            gs = [pull(c)[0] for c in cts]
            return (el, sg, lw, nl), gs
        def body(xc):
            (el, sg, lw, nl), gs = jax.vmap(per_sample)(xc)
            O = contract(gs[0], J, True)                                                          # (ch, P)
            Gs = [contract(jax.tree_util.tree_map(lambda t: t.sum(0), g), J, False) for g in gs[1:]]   # [(P,)]
            return el, sg, lw, nl, O, jnp.stack(Gs)
        el, sg, lw, nl, O, Gs = lax.map(body, xs.reshape(n // ch, ch, *xs.shape[1:]))
        el, sg, nl = el.reshape(-1), sg.reshape(-1), nl.reshape(-1)
        el = el.astype(jnp.complex128 if jnp.iscomplexobj(el) else jnp.float64)
        sg = sg.astype(jnp.complex128 if jnp.iscomplexobj(sg) else jnp.float64)
        O = O.reshape(n, -1).astype(jnp.float64); Gs = Gs.sum(0).astype(jnp.float64)
        s2, s3 = jnp.real(el * sg), jnp.real(sg)
        A = lax.psum(jnp.sum(s2), "d"); B = lax.psum(jnp.sum(s3), "d"); C = lax.psum(jnp.float64(n), "d")
        gA = Gs[0] + s2 @ O
        gB = s3 @ O + (Gs[1] if Gs.shape[0] > 1 else 0.0)
        gC = O.sum(0)
        gA, gB, gC = (lax.psum(t, "d") for t in (gA, gB, gC))
        NS = lax.psum(jnp.sum(jnp.real(nl.astype(sg.dtype) * sg)), "d")
        return A, B, C, gA, gB, gC, gC, lax.psum(O.T @ O, "d"), (el, sg), NS
    def local_proj(d0, J, xs):
        """sampling with the unprojected |w|; reweighting rw = |w_proj|/|w_unproj| (stop-gradient on the sampling weight), so that
        A = sum Re(E s rw), B = sum Re(s rw) and their theta-derivatives already contain d rw; SR metric from O = d log|w_proj| weighted by rw."""
        n = xs.shape[0]; ch = min(chunk, n)
        def per_sample(x):
            def f(d):
                el, ph, lwp, lws = eloc_p(d, x)
                rw = jnp.exp(lwp - lax.stop_gradient(lws)); sw = ph * rw
                return (lwp, jnp.real(el * sw), jnp.real(sw)), (el, sw, rw)
            outs, pull, (el, sw, rw) = jax.vjp(f, d0, has_aux=True)
            z = jnp.zeros_like(outs[0]); o = jnp.ones_like(outs[0])
            gs = [pull(c)[0] for c in ((o, z, z), (z, o, z), (z, z, o))]
            return (el, sw, rw), gs
        def body(xc):
            (el, sw, rw), gs = jax.vmap(per_sample)(xc)
            O = contract(gs[0], J, True)
            Gs = [contract(jax.tree_util.tree_map(lambda t: t.sum(0), g), J, False) for g in gs[1:]]
            return el, sw, rw, O, jnp.stack(Gs)
        el, sw, rw, O, Gs = lax.map(body, xs.reshape(n // ch, ch, *xs.shape[1:]))
        el = el.reshape(-1).astype(jnp.complex128); sw = sw.reshape(-1).astype(jnp.complex128); rw = rw.reshape(-1).astype(jnp.float64)
        O = O.reshape(n, -1).astype(jnp.float64); Gs = Gs.sum(0).astype(jnp.float64)
        A = lax.psum(jnp.sum(jnp.real(el * sw)), "d"); B = lax.psum(jnp.sum(jnp.real(sw)), "d"); C = lax.psum(jnp.float64(n), "d")
        gA, gB = lax.psum(Gs[0], "d"), lax.psum(Gs[1], "d")
        Os = lax.psum((rw[:, None] * O).sum(0), "d"); OO = lax.psum((rw[:, None] * O).T @ O, "d"); W = lax.psum(jnp.sum(rw), "d")
        return A, B, C, gA, gB, Os, Os, OO, (el, sw), W
    if nambu and proj:
        fusedp = jax.jit(jax.shard_map(local_proj, mesh=mesh, in_specs=(P(), P(), P("d")),
                                       out_specs=(P(), P(), P(), P(), P(), P(), P(), P(), (P("d"), P("d")), P()), check_vma=False))
        return prep, fusedp
    fused = jax.jit(jax.shard_map(local, mesh=mesh, in_specs=(P(), P(), P("d")),
                                  out_specs=(P(), P(), P(), P(), P(), P(), P(), P(), (P("d"), P("d")), P()), check_vma=False))
    return prep, fused
