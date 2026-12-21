"""Tangent-space linear response of the twist energy (linear method), called from nqs_sbp.py --linresp.

Twisted H: <x|H(A)|x'> = h_xx' exp(i A D_xx'), D = x-displacement of the hopping electron (t, t', t'').
Variational psi(A) = psi0 + A psi1, psi1 = sum_k c_k (O_k - <O_k>) psi0 (real parameter directions c, O = d log psi).
With psi0 optimized (energy gradient dropped; it is even under x-mirror, the J coupling is odd):
  E(A) - E0 = A^2 E2(c),  E2(c) = -S_DD/2 + 2 b.c + c.M.c,  rho = E2/(2N)
  S_DD = Re<sum_conn r D^2>, r = h psi0(x')/psi0(x);  b = Re<conj(Obar_x) J_loc>, J_loc = sum_conn i D r
  M = Re<Obar_x^H sum_conn r Obar_x'> - E0 S,  S = Re<Obar^H Obar>
Train/test: c = -(M_sym + eps S + lam I)^-1 b from the train half; E2(c) evaluated on the test half (honest, variational
for that fixed c). Scan eps, lam. Dense P x P matrices (fine for P ~ 3e4 on the i9: 6 GB each).
"""
import json
import time

import jax
import jax.numpy as jnp
import netket as nk
import numpy as np
import scipy.linalg as sl

FSCALE = 1.0
LRFEAT = False   # append pure-phase feature directions (phase_resp.features, FEAT set by caller)


def half_stats(vs, H, X, Lx, chunk, t0, lab):
    Ns2 = X.shape[1]; xs = np.arange(Ns2) % (Ns2 // 2) % Lx
    n = len(X); P = vs.n_parameters
    import phase_resp
    featf = (lambda y: phase_resp.features(y, Lx, Ns2 // 2 // Lx) - phase_resp.features(phase_resp.mirror(y, Lx, Ns2 // 2 // Lx), Lx, Ns2 // 2 // Lx)) if LRFEAT else None
    if LRFEAT:
        P += featf(X[:2]).shape[1]                                    # extra pure-phase directions i*P_a(x)
    O = np.zeros((n, P), np.complex128); V = np.zeros((n, P), np.complex128)
    El = np.zeros(n, np.complex128); Jl = np.zeros(n, np.complex128); Sdd = np.zeros(n)
    jac = lambda s: np.asarray(nk.jax.jacobian(vs._apply_fun, vs.parameters, jnp.asarray(s), vs.model_state,
                                               mode="complex", dense=True, chunk_size=chunk * 8))
    for k in range(0, n, chunk):
        x = X[k:k + chunk]; B = len(x)
        xp, mel = H.get_conn_padded(jnp.asarray(x)); xp = np.asarray(xp); mel = np.asarray(mel); C = xp.shape[1]
        lx = np.asarray(vs.log_value(jnp.asarray(x)))
        lxp = np.asarray(vs.log_value(jnp.asarray(xp.reshape(-1, Ns2)))).reshape(B, C)
        r = mel * np.exp(lxp - lx[:, None]); r[mel == 0] = 0.0
        diff = xp - x[:, None, :]
        D = ((((diff == -1) @ xs) - ((diff == 1) @ xs) + Lx // 2) % Lx) - Lx // 2
        D = np.where(np.abs(diff).sum(2) == 2, D, 0)
        El[k:k + B] = r.sum(1); Jl[k:k + B] = (1j * D * r).sum(1); Sdd[k:k + B] = (D ** 2 * r.real).sum(1)
        jx = jac(x); jx = jx[:, 0] + 1j * jx[:, 1]
        if LRFEAT:
            jx = np.concatenate([jx, 1j * featf(x) * FSCALE], 1)
        O[k:k + B] = jx
        nz = np.nonzero(mel.reshape(-1))[0]                           # only real connections
        jp = jac(xp.reshape(-1, Ns2)[nz]); Op = jp[:, 0] + 1j * jp[:, 1]
        if LRFEAT:
            Op = np.concatenate([Op, 1j * featf(xp.reshape(-1, Ns2)[nz]) * FSCALE], 1)
        w = r.reshape(-1)[nz]; rows = nz // C
        Vb = np.zeros((B, P), np.complex128)
        for q in range(B):                                            # sum_conn r O_x'
            sel = rows == q
            Vb[q] = w[sel] @ Op[sel]
        V[k:k + B] = Vb
        if (k // chunk) % 20 == 0:
            print(f"linresp {lab}: {k + B}/{n} ({time.time() - t0:.0f}s)", flush=True)
    m = O.mean(0); E0 = El.mean().real
    O -= m; V -= El[:, None] * m[None, :]
    S = (O.conj().T @ O).real / n
    M = (O.conj().T @ V).real / n - E0 * S
    b = (O.conj().T @ Jl).real / n
    return dict(S=S, M=M, b=b, Sdd=Sdd.mean(), dSdd=Sdd.std() / np.sqrt(n), E0=E0, Jim=Jl.mean().imag, Jre=Jl.mean().real)


def run(vs, H, a, Lx, Ly):
    t0 = time.time(); N = Lx * Ly; Ns2 = 2 * N
    S_ = []
    while sum(s.shape[0] for s in S_) < a.neval:
        S_.append(np.asarray(vs.sample()).reshape(-1, Ns2))
    X = np.concatenate(S_)[:a.neval]; h = len(X) // 2
    if LRFEAT:   # scale feature columns to the typical spread of the NQS log-derivatives (relative S threshold)
        global FSCALE
        import phase_resp
        Ly_ = N // Lx; F = phase_resp.features(X[:512], Lx, Ly_) - phase_resp.features(phase_resp.mirror(X[:512], Lx, Ly_), Lx, Ly_)
        jq = np.asarray(nk.jax.jacobian(vs._apply_fun, vs.parameters, jnp.asarray(X[:256]), vs.model_state, mode='complex', dense=True))
        on = np.median(np.abs(jq[:, 0] + 1j * jq[:, 1] - (jq[:, 0] + 1j * jq[:, 1]).mean(0)).std(0) + 1e-12)
        FSCALE = on / (F.std(0) + 1e-12)
        print('feature scale (median):', np.median(FSCALE), flush=True)
    tr = half_stats(vs, H, X[:h], Lx, a.prchunk, t0, "train")
    te = half_stats(vs, H, X[h:], Lx, a.prchunk, t0, "test")
    Msym = 0.5 * (tr["M"] + tr["M"].T)
    out = []
    rf = -te["Sdd"] / (4 * N)
    sv, Us = np.linalg.eigh(tr["S"])
    for stol in [1e-3, 1e-4, 1e-5, 1e-6]:
        keep = sv > stol * sv.max(); T = Us[:, keep] / np.sqrt(sv[keep])      # S-whitened basis (P x k)
        Mt = T.T @ Msym @ T; bt = T.T @ tr["b"]
        mu, W = np.linalg.eigh(Mt); bw = W.T @ bt
        print(f"stol {stol:g}: k={keep.sum()}, mu min {mu.min():.3g} max {mu.max():.3g}, #mu<0: {(mu < 0).sum()}", flush=True)
        for mfl in [0.0, 1.0, 2.0]:
            sel = mu > mfl
            c = T @ (W[:, sel] @ (-bw[sel] / mu[sel]))
            E2tr = -tr["Sdd"] / 2 + 2 * tr["b"] @ c + c @ tr["M"] @ c
            E2te = -te["Sdd"] / 2 + 2 * te["b"] @ c + c @ te["M"] @ c
            out.append(dict(stol=stol, mufloor=mfl, k=int(keep.sum()), nsel=int(sel.sum()), rho_train=E2tr / (2 * N),
                            rho_test=E2te / (2 * N), norm=float(c @ te["S"] @ c)))
            print(f"  mu>{mfl:g} ({sel.sum()}): rho train {E2tr / (2 * N):.5f} test {E2te / (2 * N):.5f} "
                  f"(frozen {rf:.5f}) |psi1|^2 {c @ te['S'] @ c:.3g}", flush=True)
    res = dict(tag=a.tag, init=a.init, n=int(len(X)), P=int(vs.n_parameters), rho_frozen=float(rf),
               drho_frozen=float(te["dSdd"] / (4 * N)), E0=te["E0"], Jim=te["Jim"], Jre=te["Jre"], scan=out,
               time=time.time() - t0)
    print(json.dumps(res), flush=True)
    open(a.tag + "_linresp.json", "w").write(json.dumps(res))


def evaldir(vs, H, a, Lx, Ly, cdir):
    """E2 along a fixed parameter direction c (pytree), e.g. (theta_twisted - theta_0)/A from a warm-started twist run.
    Only forward + JVP (no Jacobians). Also the first-order energy-gradient term g.c (training drift along c)."""
    t0 = time.time(); N = Lx * Ly; Ns2 = 2 * N; xs = np.arange(Ns2) % N % Lx
    ms = vs.model_state; pars = vs.parameters
    f = lambda p, s: vs._apply_fun({"params": p, **ms}, s)
    jvp = jax.jit(lambda s: jax.jvp(lambda p: f(p, s), (pars,), (cdir,)))
    S_ = []
    while sum(s.shape[0] for s in S_) < a.neval:
        S_.append(np.asarray(vs.sample()).reshape(-1, Ns2))
    X = np.concatenate(S_)[:a.neval]; n = len(X)
    phx = np.zeros(n, complex); El = np.zeros(n, complex); Jl = np.zeros(n, complex); Sdd = np.zeros(n)
    Hp = np.zeros(n, complex)                         # sum_conn r phi(x')
    for k in range(0, n, a.prchunk):
        x = X[k:k + a.prchunk]; B = len(x)
        xp, mel = H.get_conn_padded(jnp.asarray(x)); xp = np.asarray(xp); mel = np.asarray(mel); C = xp.shape[1]
        lx, dx = map(np.asarray, jvp(jnp.asarray(x)))
        lxp, dxp = map(np.asarray, jvp(jnp.asarray(xp.reshape(-1, Ns2))))
        lxp = lxp.reshape(B, C); dxp = dxp.reshape(B, C)
        r = mel * np.exp(lxp - lx[:, None]); r[mel == 0] = 0.0
        diff = xp - x[:, None, :]
        D = ((((diff == -1) @ xs) - ((diff == 1) @ xs) + Lx // 2) % Lx) - Lx // 2
        D = np.where(np.abs(diff).sum(2) == 2, D, 0)
        phx[k:k + B] = dx; El[k:k + B] = r.sum(1); Jl[k:k + B] = (1j * D * r).sum(1)
        Sdd[k:k + B] = (D ** 2 * r.real).sum(1); Hp[k:k + B] = (r * dxp).sum(1)
    m = phx.mean(); E0 = El.mean().real
    pb = phx - m; Hpb = Hp - El * m                       # centered phi on x and x'
    bc = (np.conj(pb) * Jl).real.mean()
    cMc = (np.conj(pb) * Hpb).real.mean() - E0 * (np.abs(pb) ** 2).mean()
    gc = 2 * (np.conj(pb) * (El - E0)).real.mean()
    E2 = -Sdd.mean() / 2 + 2 * bc + cMc
    res = dict(tag=a.tag, dir=a.lrdir, A=a.lrdirA, n=n, rho_frozen=float(-Sdd.mean() / (4 * N)), rho_dir=float(E2 / (2 * N)),
               bc=float(bc), cMc=float(cMc), gc=float(gc), norm=float((np.abs(pb) ** 2).mean()), time=time.time() - t0)
    print(json.dumps(res), flush=True)


def run_proj(vs, H, a, Lx, Ly):
    """Memory-lean version for the GPU box: basis T (P x kmax) = S-whitened top eigen-directions of the train samples
    (via the 2n x 2n Gram matrix), Jacobians on connections projected onto T on the device. Only n x k arrays on host."""
    t0 = time.time(); N = Lx * Ly; Ns2 = 2 * N; xs = np.arange(Ns2) % N % Lx
    S_ = []
    while sum(s.shape[0] for s in S_) < a.neval:
        S_.append(np.asarray(vs.sample()).reshape(-1, Ns2))
    X = np.concatenate(S_)[:a.neval]; h = len(X) // 2
    jac = lambda s: nk.jax.jacobian(vs._apply_fun, vs.parameters, jnp.asarray(s), vs.model_state, mode="complex",
                                    dense=True, chunk_size=a.prchunk * 8)
    # 1) train-sample Jacobians -> whitened basis
    Otr = np.concatenate([np.asarray(jac(X[k:k + a.prchunk * 8]), np.float32) for k in range(0, h, a.prchunk * 8)])
    Otr = Otr[:, 0] + 1j * Otr[:, 1]; Otr -= Otr.mean(0)                  # (h, P) complex64, centered
    Z = np.concatenate([Otr.real, Otr.imag]).astype(np.float64)           # (2h, P)
    s, U = np.linalg.eigh(Z @ Z.T); s = s[::-1]; U = U[:, ::-1]
    kmax = int(min(a.lrproj, (s > 1e-10 * s[0]).sum()))
    T = (Z.T @ U[:, :kmax]) * (np.sqrt(h) / s[:kmax])                     # (P, kmax): T^T S T = I on train
    del Z, Otr
    print(f"linresp_proj: basis k={kmax}, S eig ratio at k: {s[kmax - 1] / s[0]:.2e} ({time.time() - t0:.0f}s)", flush=True)
    Tj = jnp.asarray(T, jnp.float32)
    proj = jax.jit(lambda J: (J[:, 0].astype(jnp.float32) @ Tj) + 1j * (J[:, 1].astype(jnp.float32) @ Tj))

    def stats(Xh, lab):
        n = len(Xh); OT = np.zeros((n, kmax), complex); VT = np.zeros((n, kmax), complex)
        El = np.zeros(n, complex); Jl = np.zeros(n, complex); Sdd = np.zeros(n)
        for k in range(0, n, a.prchunk):
            x = Xh[k:k + a.prchunk]; B = len(x)
            xp, mel = H.get_conn_padded(jnp.asarray(x)); xp = np.asarray(xp); mel = np.asarray(mel); C = xp.shape[1]
            lx = np.asarray(vs.log_value(jnp.asarray(x)))
            lxp = np.asarray(vs.log_value(jnp.asarray(xp.reshape(-1, Ns2)))).reshape(B, C)
            r = mel * np.exp(lxp - lx[:, None]); r[mel == 0] = 0.0
            diff = xp - x[:, None, :]
            D = ((((diff == -1) @ xs) - ((diff == 1) @ xs) + Lx // 2) % Lx) - Lx // 2
            D = np.where(np.abs(diff).sum(2) == 2, D, 0)
            El[k:k + B] = r.sum(1); Jl[k:k + B] = (1j * D * r).sum(1); Sdd[k:k + B] = (D ** 2 * r.real).sum(1)
            OT[k:k + B] = np.asarray(proj(jac(x)))
            nz = np.nonzero(mel.reshape(-1))[0]; rows = nz // C; w = r.reshape(-1)[nz]
            Pp = np.concatenate([np.asarray(proj(jac(xp.reshape(-1, Ns2)[nz[q:q + a.prchunk * 8]])))
                                 for q in range(0, len(nz), a.prchunk * 8)])
            Vb = np.zeros((B, kmax), complex); np.add.at(Vb, rows, w[:, None] * Pp); VT[k:k + B] = Vb
            if (k // a.prchunk) % 20 == 0:
                print(f"linresp_proj {lab}: {k + B}/{n} ({time.time() - t0:.0f}s)", flush=True)
        m = OT.mean(0); E0 = El.mean().real; OT -= m; VT -= El[:, None] * m[None, :]
        S = (OT.conj().T @ OT).real / n
        return dict(S=S, M=(OT.conj().T @ VT).real / n - E0 * S, b=(OT.conj().T @ Jl).real / n, Sdd=Sdd.mean(),
                    dSdd=Sdd.std() / np.sqrt(n), E0=E0)

    tr = stats(X[:h], "train"); te = stats(X[h:], "test")
    rf = -te["Sdd"] / (4 * N); out = []
    for k in sorted({q for q in [100, 111, 250, 326, 500, 679, 1000, 1364, 1500, 2000, 3000, 4000, 6000] if q < kmax} | {kmax}):
        Mt = 0.5 * (tr["M"][:k, :k] + tr["M"][:k, :k].T); St = tr["S"][:k, :k]
        sv, Us = np.linalg.eigh(St); W0 = Us / np.sqrt(sv)                   # re-whiten (St ~ I)
        mu, W = np.linalg.eigh(W0.T @ Mt @ W0); bw = W.T @ (W0.T @ tr["b"][:k]); sel = mu > 0
        cvec = W0 @ (W[:, sel] @ (-bw[sel] / mu[sel]))
        E2tr = -tr["Sdd"] / 2 + 2 * tr["b"][:k] @ cvec + cvec @ tr["M"][:k, :k] @ cvec
        E2te = -te["Sdd"] / 2 + 2 * te["b"][:k] @ cvec + cvec @ te["M"][:k, :k] @ cvec
        out.append(dict(k=k, mu_min=float(mu.min()), nneg=int((~sel).sum()), rho_train=E2tr / (2 * N), rho_test=E2te / (2 * N)))
        print(f"k {k}: mu min {mu.min():.3g} (#<0 {(~sel).sum()}): rho train {E2tr / (2 * N):.5f} test {E2te / (2 * N):.5f} "
              f"(frozen {rf:.5f})", flush=True)
    res = dict(tag=a.tag, init=a.init, n=int(len(X)), P=int(vs.n_parameters), kmax=kmax, rho_frozen=float(rf),
               drho_frozen=float(te["dSdd"] / (4 * N)), E0=te["E0"], scan=out, time=time.time() - t0)
    print(json.dumps(res), flush=True)
    open(a.tag + "_linresp.json", "w").write(json.dumps(res))
