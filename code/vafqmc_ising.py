"""VAFQMC with discrete Ising HS fields (as Sorella arXiv:2101.07045) and Metropolis single-flip sampling.

exp(-dtau U n_up n_dn) = 1/2 sum_{s=+-1} exp(lam s (n_up - n_dn)) exp(-dtau U n/2),  cosh(lam) = exp(dtau U/2).
Same ansatz as vafqmc.py with x -> sigma in {+1,-1}, a_l -> lam_l (variational, per site and layer), uniform field weight.
Sampling target |w| = |<L|R>|; discrete flips jump across nodes of the overlap (HMC on continuous fields cannot).

Overlap as one chain of 2L diagonal layers (ket layers 1..L, then bra layers L..1), T symmetric so E^T = E:
    O_s = phi^T F_2L D_2L-1 F_2L-1 ... D_0 F_0 phi,  F_0 = E_0, F_k = E_k (k<L), F_L = E_L E_L, F_k = E_2L-k (k>L), F_2L = E_0.
Layer k: O = G_k D_k B_k, G_k = phi^T F_2L ... D_k+1 F_k+1 (precomputed backwards, unchanged while sweeping upwards),
B_k = F_k D_k-1 ... F_0 phi. Flip of site i: O' = O + delta G[:, i] B[i, :] -> ratio 1 + delta B[i] O^-1 G[:, i], Sherman-Morrison.
O^-1 is recomputed from scratch at the start of every layer.
"""
import argparse, json, time, pickle
import numpy as np
import jax, jax.numpy as jnp
from jax import lax
jax.config.update("jax_enable_x64", True)
import optax
from jax.flatten_util import ravel_pytree
from vafqmc import hopping, init_params, make_funcs, make_loss, stats, get_T, get_phis, QR, cholqr, field_flip


def chain_mats(params):
    E = jax.vmap(jax.vmap(jax.scipy.linalg.expm))(-get_T(params))  # (L+1, 2, N, N), Hermitian
    L = E.shape[0] - 1
    F = [E[0]] + [E[k] for k in range(1, L)] + [jnp.einsum("sij,sjk->sik", E[L], E[L])] + [E[2 * L - k] for k in range(L + 1, 2 * L)] + [E[0]]
    return jnp.stack(F)  # (2L+1, 2, N, N)


def make_sweep():
    def one_chain(key, params, F, xx):
        a = params["a"]
        L, N = a.shape
        lam = jnp.concatenate([a, a[::-1]])            # (2L, N)
        z = jnp.concatenate([xx[1], xx[0][::-1]])      # (2L, N)
        phis = get_phis(params)
        svals = (1.0, -1.0)
        Kz = jnp.concatenate([params["K"], params["K"][:, ::-1]], 1) if "K" in params else None   # field coupling per layer in the order of z

        # backward: G_k for both spins
        def back(G, k):  # G = G_k  ->  G_{k-1} = G_k D_k F_k
            Gs = G
            out = Gs
            new = tuple(Gs[si] * jnp.exp(svals[si] * lam[k] * z[k])[None, :] @ F[k, si] for si in range(2))
            if QR:   # acceptance ratios are invariant under G -> Y G, B -> B X: orthonormalise rows of G / columns of B
                # every QR layers; the predicate depends only on the (unbatched) layer index, so lax.cond stays a cond under vmap
                new = lax.cond(k % QR == 0, lambda t: tuple(cholqr(g.T)[0].T for g in t), lambda t: t, new)
            return new, out
        G_top = tuple(phis[si].conj().T @ F[2 * L, si] for si in range(2))   # bra: phi^dagger
        if QR:
            G_top = tuple(cholqr(g.T)[0].T for g in G_top)
        _, Gall = lax.scan(back, G_top, jnp.arange(2 * L - 1, -1, -1))
        Gall = tuple(g[::-1] for g in Gall)            # Gall[si][k] = G_k

        B0 = tuple(F[0, si] @ phis[si] for si in range(2))
        if QR:
            B0 = tuple(cholqr(b)[0] for b in B0)
        keys = jax.random.split(key, 2 * L)

        def layer(B, inp):
            k, kk, Gk_up, Gk_dn = inp
            Gk = (Gk_up, Gk_dn)
            zk, lk = z[k], lam[k]
            d = tuple(jnp.exp(svals[si] * lk * zk) for si in range(2))
            Oinv = tuple(jnp.linalg.inv(Gk[si] @ (d[si][:, None] * B[si])) for si in range(2))
            k1, k2 = jax.random.split(kk)
            perm = jax.random.permutation(k1, N)
            us = jax.random.uniform(k2, (N,))

            def site(j, c):
                zk, d0, d1, Oi0, Oi1, nacc = c
                i = perm[j]
                ds, Ois, new = (d0, d1), (Oi0, Oi1), []
                r_tot = 1.0
                info = []
                for si in range(2):
                    fac = jnp.exp(-2.0 * svals[si] * lk[i] * zk[i])
                    delta = ds[si][i] * (fac - 1.0)
                    u = Ois[si] @ Gk[si][:, i]          # O^-1 G[:, i]
                    v = B[si][i, :] @ Ois[si]           # B[i] O^-1
                    r = 1.0 + delta * (B[si][i, :] @ u)
                    r_tot = r_tot * r
                    info.append((fac, delta, u, v, r))
                pr = jnp.abs(r_tot) if Kz is None else jnp.abs(r_tot) * field_flip(Kz[:, k], zk, i)
                acc = us[j] < pr
                outs = []
                for si in range(2):
                    fac, delta, u, v, r = info[si]
                    Oi_new = Ois[si] - (delta / r) * jnp.outer(u, v)
                    outs.append((jnp.where(acc, ds[si].at[i].multiply(fac), ds[si]), jnp.where(acc, Oi_new, Ois[si])))
                zk = jnp.where(acc, zk.at[i].multiply(-1.0), zk)
                return (zk, outs[0][0], outs[1][0], outs[0][1], outs[1][1], nacc + acc)

            zk, d0, d1, _, _, nacc = lax.fori_loop(0, N, site, (zk, d[0], d[1], Oinv[0], Oinv[1], 0))
            Bn = (F[k + 1, 0] @ (d0[:, None] * B[0]), F[k + 1, 1] @ (d1[:, None] * B[1]))
            if QR:
                Bn = lax.cond(k % QR == QR - 1, lambda t: tuple(cholqr(b)[0] for b in t), lambda t: t, Bn)
            return Bn, (zk, nacc)

        _, (znew, naccs) = lax.scan(layer, B0, (jnp.arange(2 * L), keys, Gall[0], Gall[1]))
        xx_new = jnp.stack([znew[L:][::-1], znew[:L]])
        return xx_new, jnp.sum(naccs) / (2 * L * N)

    @jax.jit
    def sweep(key, params, xs):
        F = chain_mats(params)
        keys = jax.random.split(key, xs.shape[0])
        xs, acc = jax.vmap(one_chain, in_axes=(0, None, None, 0))(keys, params, F, xs)
        return xs, acc.mean()
    return sweep


def flip_ratios(params, xx):
    """w(x with field (k, i) flipped) / w(x) for all 2 L N fields, order as in make_sweep (ket layers 1..L, bra layers L..1)."""
    F = chain_mats(params); a = params["a"]; L, N = a.shape; lam = jnp.concatenate([a, a[::-1]]); z = jnp.concatenate([xx[1], xx[0][::-1]]); r = jnp.ones((2 * L, N), F.dtype)
    for si, (s, phi) in enumerate(zip((1., -1.), get_phis(params))):
        d = jnp.exp(s * lam * z); G = [cholqr((phi.conj().T @ F[2 * L, si]).T)[0].T]
        for k in range(2 * L - 1, 0, -1): G.append(cholqr(((G[-1] * d[k][None]) @ F[k, si]).T)[0].T)
        G = G[::-1]; B = cholqr(F[0, si] @ phi)[0]; out = []
        for k in range(2 * L):
            DB = d[k][:, None] * B; out.append(1 + (jnp.exp(-2 * s * lam[k] * z[k]) - 1) * jnp.einsum("ij,ji->i", DB, jnp.linalg.solve(G[k] @ DB, G[k])))
            if k < 2 * L - 1: B = cholqr(F[k + 1, si] @ DB)[0]
        r = r * jnp.stack(out)
    return r


def make_logdens_allflip():
    """Sampling weight of --allflip: log pi(x), pi(x) = |w(x)| + sum over all fields (k, i) of |w(x with this field flipped)|. Sampling: a configuration of the usual chain (weight |w|) with one randomly chosen field
    flipped (or none, probability 1 / (2 L N + 1)) has exactly the distribution pi. pi vanishes only where w and all its one-flip neighbours vanish, in all time slices: no heavy tails, also for derivatives
    with respect to a field that acts in every step (the bridge link of Wan and Zhang, arXiv:2507.08937, sits in the middle only and does not remove those). Averages are reweighted with w / pi."""
    from vafqmc import propagate
    def ld(params, xx):
        l = 0.
        for (R, lr, _), (Lm, ll, _) in zip(propagate(params, xx[1]), propagate(params, xx[0])): l = l + jnp.linalg.slogdet(Lm.conj().T @ R)[1] + lr + ll
        return l + jnp.log1p(jnp.sum(jnp.abs(flip_ratios(params, xx))))
    return ld


def make_sr(logdens, chunk):
    """Stochastic reconfiguration (natural gradient), Woodbury form in sample space (float64):
    O_k(x) = d log|w(x)| / d theta_k (as Sorella Eq. 18: real parts), S = cov(O) over the sampled |w| distribution,
    delta = (S + eps I)^-1 g = (g - Ob^T (eps I + Ob Ob^T)^-1 Ob g) / eps,  Ob = (O - <O>) / sqrt(n), eps = eps_rel * tr(S)/P."""
    lw = lambda p, x: logdens(p, x)   # + Gaussian term is constant for Ising fields
    def jac(params, xs):
        flat, unrav = ravel_pytree(params)
        g1 = lambda f, x: jax.grad(lambda ff: lw(unrav(ff), x))(f)
        n = xs.shape[0]
        return lax.map(lambda xc: jax.vmap(g1, in_axes=(None, 0))(flat, xc), xs.reshape(n // chunk, chunk, *xs.shape[1:])).reshape(n, -1)
    jac = jax.jit(jac)

    @jax.jit
    def solve(O, g, eps_rel):
        n = O.shape[0]
        Ob = (O - O.mean(0)) / jnp.sqrt(n)
        eps = eps_rel * jnp.sum(Ob ** 2) / O.shape[1]
        T = Ob @ Ob.T + eps * jnp.eye(n)
        return (g - Ob.T @ jnp.linalg.solve(T, Ob @ g)) / eps
    return jac, solve


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("Lx", type=int); ap.add_argument("Ly", type=int)
    ap.add_argument("Nup", type=int); ap.add_argument("Ndn", type=int); ap.add_argument("U", type=float)
    ap.add_argument("tag")
    ap.add_argument("--tp", type=float, default=0.0); ap.add_argument("--tpp", type=float, default=0.0)
    ap.add_argument("--apbcx", action="store_true")
    ap.add_argument("--A", type=float, default=0.0, help="Peierls twist along x (complex hopping); final eval measures <dH/dA>")
    ap.add_argument("--L", type=int, default=4); ap.add_argument("--tau", type=float, default=1.0)
    ap.add_argument("--af", type=float, default=0.0)
    ap.add_argument("--chains", type=int, default=512); ap.add_argument("--sweeps", type=int, default=1)
    ap.add_argument("--iters", type=int, default=0); ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--burn", type=int, default=50); ap.add_argument("--chunk", type=int, default=512)
    ap.add_argument("--every", type=int, default=10); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--neval", type=int, default=0)
    ap.add_argument("--init", default=None)
    ap.add_argument("--sr", action="store_true", help="stochastic reconfiguration instead of Adam (lr = SR step)")
    ap.add_argument("--sr_eps", type=float, default=1e-3, help="diagonal shift relative to tr(S)/P")
    ap.add_argument("--maxstep", type=float, default=0.1, help="SR: max |lr*delta| (trust region, Euclidean)")
    a = ap.parse_args()

    h = hopping(a.Lx, a.Ly, a.tp, a.tpp, apbcx=a.apbcx, A=a.A)
    dh = hopping(a.Lx, a.Ly, a.tp, a.tpp, apbcx=a.apbcx, A=a.A, deriv=True) if a.A else None
    N = a.Lx * a.Ly
    params = init_params(h, a.Nup, a.Ndn, a.U, a.L, a.tau, a.af, a.seed, Lx=a.Lx)
    dtau = a.tau / a.L
    params["a"] = jnp.full((a.L, N), np.arccosh(np.exp(dtau * a.U / 2)))
    if a.init:
        p0 = params
        params = jax.tree_util.tree_map(jnp.array, pickle.load(open(a.init, "rb")))
        if a.A and "Ti" not in params:   # warm start from an untwisted state: add the twist phases of T, phi imaginary part 0
            params.update(Ti=p0["Ti"], phi_up_i=jnp.zeros_like(params["phi_up"]), phi_dn_i=jnp.zeros_like(params["phi_dn"]))
            print("init: added twist phases to loaded (untwisted) parameters", flush=True)
    eloc_fn, logdens, _ = make_funcs(h, a.U, 0.0, dh)
    logw_fn = jax.jit(jax.vmap(lambda p, x: logdens(p, x) + 0.5 * jnp.sum(x ** 2), in_axes=(None, 0)))
    sweep = make_sweep()
    loss = make_loss(eloc_fn, min(a.chunk, a.chains))
    vg_loss = jax.jit(jax.value_and_grad(loss, has_aux=True))
    loss_j = jax.jit(loss)
    opt = optax.adam(a.lr); ost = opt.init(params)
    if a.sr:
        sr_jac, sr_solve = make_sr(logdens, min(a.chunk, a.chains))
    key = jax.random.PRNGKey(a.seed)
    key, k = jax.random.split(key)
    xs = jnp.where(jax.random.bernoulli(k, 0.5, (a.chains, 2, a.L, N)), 1.0, -1.0)
    print(f"VAFQMC-Ising {a.Lx}x{a.Ly} {a.Nup}+{a.Ndn} U={a.U} tp={a.tp} tpp={a.tpp} L={a.L} tau={a.tau} A={a.A} lam0={float(params['a'][0,0]):.4f}", flush=True)
    t0 = time.time()
    for b in range(a.burn):
        key, k = jax.random.split(key); xs, acc = sweep(k, params, xs)
    print(f"burn-in {a.burn} sweeps, acc {float(acc):.2f}, {time.time()-t0:.1f}s", flush=True)
    hist = []
    for it in range(1, a.iters + 1):
        for _ in range(a.sweeps):
            key, k = jax.random.split(key); xs, acc = sweep(k, params, xs)
        (E, (el, sg, rw)), grads = vg_loss(params, xs, logw_fn(params, xs))
        if a.sr:
            gflat, unrav = ravel_pytree(grads)
            d = sr_solve(sr_jac(params, xs), gflat, a.sr_eps)
            step = a.lr * d; nrm = float(jnp.linalg.norm(step))
            if nrm > a.maxstep: step = step * (a.maxstep / nrm)
            srn = nrm
            pflat, _ = ravel_pytree(params)
            params = unrav(pflat - step)
        else:
            upd, ost = opt.update(grads, ost, params)
            params = optax.apply_updates(params, upd)
        if it % a.every == 0 or it == 1:
            Em, err, s = stats(el, sg * rw)
            hist.append((it, Em, err, s, float(acc)))
            print(f"it {it}: E={Em:.5f} +- {err:.5f}  E/N={Em/N:.5f}  <s>={s:.3f}  acc={float(acc):.2f}" + (f"  |step|={srn:.3f}" if a.sr else "") + f" ({time.time()-t0:.0f}s)", flush=True)
    pickle.dump(jax.tree_util.tree_map(np.asarray, params), open(a.tag + ".pkl", "wb"))
    res = {"Lx": a.Lx, "Ly": a.Ly, "Nup": a.Nup, "Ndn": a.Ndn, "U": a.U, "tp": a.tp, "tpp": a.tpp, "L": a.L, "tau": a.tau,
           "iters": a.iters, "chains": a.chains, "lr": a.lr, "hist": hist, "fields": "ising"}
    if a.neval:
        els, sgs, jls = [], [], []
        if a.A:
            ch = min(a.chunk, a.chains)
            jf = jax.jit(lambda p, x: lax.map(lambda xc: jax.vmap(eloc_fn.jloc, in_axes=(None, 0))(p, xc)[0],
                                              x.reshape(-1, ch, *x.shape[1:])).reshape(-1))
        for _ in range(a.neval):
            for _ in range(a.sweeps):
                key, k = jax.random.split(key); xs, acc = sweep(k, params, xs)
            _, (el, sg, rw) = loss_j(params, xs, logw_fn(params, xs))
            els.append(np.asarray(el)); sgs.append(np.asarray(sg * rw))
            if a.A: jls.append(np.asarray(jf(params, xs)))
        el, sg = np.stack(els).T.reshape(-1), np.stack(sgs).T.reshape(-1)
        np.savez(a.tag + "_samples.npz", el=np.stack(els), sg=np.stack(sgs))
        E, err, s = stats(el, sg, nblk=32)
        cs = np.sign(np.real(np.stack(sgs))).mean(0)
        print(f"per-chain sign: frac |mean|=1: {np.mean(np.abs(cs) == 1):.3f}, frac chains mean<0: {np.mean(cs < 0):.3f}", flush=True)
        res.update(E=E, dE=err, sign=s, nsamp=len(el))
        if a.A:
            jl = np.stack(jls).T.reshape(-1)
            J, dJ, _ = stats(jl, sg, nblk=32)
            res.update(J=J, dJ=dJ, rho_slope=J / (4 * N * a.A), drho=dJ / (4 * N * a.A))
            print(f"current <dH/dA> = {J:.5f} +- {dJ:.5f};  rho_slope = J/(4 N A) = {J/(4*N*a.A):.4f} +- {dJ/(4*N*a.A):.4f}", flush=True)
        print(f"final: E={E:.5f} +- {err:.5f}  E/N={E/N:.6f}  <s>={s:.3f}  acc={float(acc):.2f} ({len(el)} samples)", flush=True)
    json.dump(res, open(a.tag + ".json", "w"))


if __name__ == "__main__":
    main()
