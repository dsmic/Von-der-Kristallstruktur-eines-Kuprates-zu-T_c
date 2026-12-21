"""Few-parameter VAFQMC ansatz after Sorella (arXiv:2101.07045, Eqs. 1, 4-9), canonical Slater version.

psi = prod_i [exp(-t_i H_MF(alpha)) exp(-h_i V)] exp(-t_{n+1} H_MF(alpha)) |phi_MF(alpha0)>   (per side; our tau = Sorella tau/2)
  H_MF(alpha)  = t K1 + t' K2 + t'' K3 + s D_AF stag            (s = +-1 spin; mu irrelevant at fixed N)
  phi_MF       = lowest orbitals of K1 + t'0 K2 + t''0 K3 + s D0 stag   (t = 1: scale irrelevant)
  h_i          = tau * softmax(w)_i  (sum h_i = tau, replaces Sorella's h_i = dtau gamma^(i-1) with the same constraint)
  t_i          = (h_i + h_{i-1})/2, h_0 = 0, t_{n+1} = h_n/2;  lam_i = c * arccosh(exp(U h_i / 2))
theta = {alpha: (t, t', t'', D_AF), alpha0: (t'0, t''0, D0), w (n), c}: ~10-15 parameters -> SR in parameter space is cheap.
build(theta) returns the dense parameter dict used by vafqmc.propagate / vafqmc_ising sweep (T, a, phi_up, phi_dn).
Options (make_builder): stripe = P (column profiles of spin field and charge potential, period P along stripe_dir, see below);
twist A along twist_dir (one direction; the orbitals of phi_MF are then tracked adiabatically from A = 0, phi_diag reports the
overlap with the lowest orbitals: a twisted state can differ from the aufbau state of the Nambu builder); --phifree; af_off.
"""
import numpy as np
import jax, jax.numpy as jnp
from jax import lax
from vafqmc import hopping


def make_builder(Lx, Ly, Nup, Ndn, U, n, tau, tp=0.0, tpp=0.0, apbcx=False, A=0.0, af0=0.3, af=0.1, seed=0, phifree=False, phibreak=1e-4,
                 apbcy=False, stripe=0, stripe_dir="x", m0=0.5, v0=0.5, twist_dir="x", af_off=False):
    """phifree: phi_MF is a free N x n matrix per spin (start: orbitals of the alpha0 mean field) instead of eigh(H0(alpha0)).
    Needed for open shells: d phi / d alpha0 ~ 1/gap diverges when the Fermi level is (nearly) degenerate.
    stripe = P > 0: the uniform AF fields D_AF, D0 are replaced by column profiles (period P along stripe_dir, Sorella's stripe ansatz):
      field_s(i) = s m_c stag_i + v_c,  c = coordinate mod P;  m (P), v (P) for H_MF and m0, v0 (P) for phi_MF (mean of v removed).
      Start (site-centred stripes at c = 0, P/2): m_c = m0 sin(2 pi c / P), v_c = v0 cos(4 pi c / P) (repels electrons -> holes on the stripes);
      H_MF profiles start at af * sin, 0."""
    N = Lx * Ly
    hk = dict(apbcx=apbcx, apbcy=apbcy, **({"A": A} if twist_dir == "x" else {"Ay": A}))   # twist A along twist_dir
    K1 = hopping(Lx, Ly, 0.0, 0.0, **hk)                                   # nn (t = 1)
    K2 = hopping(Lx, Ly, 1.0, 0.0, **hk) - K1                              # nnn diagonal bonds (coefficient = t')
    K3 = hopping(Lx, Ly, 0.0, 1.0, **hk) - K1                              # third neighbours (coefficient = t'')
    cplx = np.iscomplexobj(K1)
    stag = np.array([(-1.0) ** (i % Lx + i // Lx) for i in range(N)])
    noise = phibreak * np.random.default_rng(seed).standard_normal(N)     # fixed (not variational) on-site field in H0 only:
    # lifts shell degeneracies of phi_MF so that d phi / d alpha0 ~ 1/gap stays finite (open shells)
    if stripe:
        L_ = Lx if stripe_dir == "x" else Ly
        assert L_ % stripe == 0, "stripe period must divide the cluster length"
        col = np.array([(i % Lx) if stripe_dir == "x" else (i // Lx) for i in range(N)]) % stripe
        Pm = np.eye(stripe)[col]                                            # (N, P): site -> column of the period
        cc = np.arange(stripe)
    else:
        Pm = np.zeros((N, 1))
    K1, K2, K3, stag, noise, Pm = map(jnp.asarray, (K1, K2, K3, stag, noise, Pm))
    adiab = (A != 0.0) and not phifree
    if adiab:   # untwisted copies: phi_MF(A) occupies the orbitals adiabatically connected to the A = 0 Fermi sea (uniform Peierls gauge,
        # so states at small A stay close to those at A = 0); "lowest m" can jump to a reordered branch when levels cross (16x8: J < 0)
        hk0 = dict(apbcx=apbcx, apbcy=apbcy)
        K10 = hopping(Lx, Ly, 0.0, 0.0, **hk0); K20 = hopping(Lx, Ly, 1.0, 0.0, **hk0) - K10; K30 = hopping(Lx, Ly, 0.0, 1.0, **hk0) - K10
        K10, K20, K30 = map(jnp.asarray, (K10, K20, K30))
    if stripe:
        theta0 = {"alpha": jnp.array([1.0, tp, tpp]), "alpha0": jnp.array([tp, tpp]), "w": jnp.zeros(n), "c": jnp.array(1.0),
                  "sm": jnp.asarray(af * np.sin(2 * np.pi * cc / stripe)), "sv": jnp.zeros(stripe),
                  "sm0": jnp.asarray(m0 * np.sin(2 * np.pi * cc / stripe)), "sv0": jnp.asarray(v0 * np.cos(4 * np.pi * cc / stripe))}
    elif af_off:   # spin-symmetric ansatz: no AF field in H_MF and phi_MF (paramagnetic closed-shell Slater start)
        theta0 = {"alpha": jnp.array([1.0, tp, tpp]), "alpha0": jnp.array([tp, tpp]), "w": jnp.zeros(n), "c": jnp.array(1.0)}
    else:
        theta0 = {"alpha": jnp.array([1.0, tp, tpp, af]), "alpha0": jnp.array([tp, tpp, af0]),
                  "w": jnp.zeros(n), "c": jnp.array(1.0)}
    def field(s, th, suffix):     # on-site field of the mean-field Hamiltonian for spin s
        if stripe:
            m, v = th["sm" + suffix], th["sv" + suffix]
            return s * (Pm @ m) * stag + Pm @ (v - jnp.mean(v))
        if af_off:
            return jnp.zeros(N)
        d = th["alpha" + suffix][-1]
        return s * d * stag
    def mf_orbitals(th):
        t2o, t3o = th["alpha0"][0], th["alpha0"][1]
        out = []
        for s, m in ((1.0, Nup), (-1.0, Ndn)):
            e, v = jnp.linalg.eigh(K1 + t2o * K2 + t3o * K3 + jnp.diag(field(s, th, "0") + noise))
            if adiab:
                e0, v0 = jnp.linalg.eigh(K10 + t2o * K20 + t3o * K30 + jnp.diag(field(s, th, "0") + noise))
                w = jnp.sum(jnp.abs(jnp.conj(v0[:, :m]).T @ v) ** 2, axis=0)            # weight of each A-orbital in the A=0 Fermi sea
                idx = jnp.sort(jnp.argsort(-lax.stop_gradient(w))[:m])
                out.append(v[:, idx])
            else:
                out.append(v[:, :m])
        return out
    def phi_diag(th):   # diagnostics: min overlap weight of the selected orbitals, and whether they are the lowest ones
        if not adiab or "alpha0" not in th: return None
        t2o, t3o = th["alpha0"][0], th["alpha0"][1]; r = []
        for s, m in ((1.0, Nup), (-1.0, Ndn)):
            e, v = np.linalg.eigh(np.asarray(K1 + t2o * K2 + t3o * K3 + jnp.diag(field(s, th, "0") + noise)))
            e0, v0 = np.linalg.eigh(np.asarray(K10 + t2o * K20 + t3o * K30 + jnp.diag(field(s, th, "0") + noise)))
            w = np.sum(np.abs(v0[:, :m].conj().T @ v) ** 2, axis=0); idx = np.sort(np.argsort(-w)[:m])
            r.append((float(w[idx].min()), bool(np.all(idx == np.arange(m)))))
        return r
    for s_, m_ in ((1.0, Nup), (-1.0, Ndn)):
        e_ = np.linalg.eigvalsh(np.asarray(K1 + tp * K2 + tpp * K3 + jnp.diag(field(s_, theta0, "0") + noise)))
        print(f"phi_MF start: spin {s_:+.0f} gap at the Fermi level e[{m_}]-e[{m_-1}] = {e_[m_] - e_[m_-1]:.4f}", flush=True)
    if phifree:
        pu, pd = mf_orbitals(theta0); del theta0["alpha0"]
        for k_ in ("sm0", "sv0"): theta0.pop(k_, None)
        theta0.update(phi_up=jnp.real(pu), phi_dn=jnp.real(pd))
        if cplx: theta0.update(phi_up_i=jnp.imag(pu), phi_dn_i=jnp.imag(pd))

    def build(th):
        t, t2, t3 = th["alpha"][0], th["alpha"][1], th["alpha"][2]
        h = tau * jax.nn.softmax(th["w"])                                  # (n,)
        hp = jnp.concatenate([jnp.zeros(1), h])
        ts = jnp.concatenate([(hp[1:] + hp[:-1]) / 2, h[-1:] / 2])         # (n+1,) kinetic steps
        Hs = jnp.stack([t * K1 + t2 * K2 + t3 * K3 + jnp.diag(field(s, th, "")) for s in (1.0, -1.0)])   # (2, N, N)
        T = ts[:, None, None, None] * Hs[None]                             # (n+1, 2, N, N)
        a = (th["c"] * jnp.arccosh(jnp.exp(U * h / 2)))[:, None] * jnp.ones((1, N))
        if phifree:
            p = {"T": jnp.real(T), "a": a, "phi_up": th["phi_up"], "phi_dn": th["phi_dn"]}
            if cplx: p.update(Ti=jnp.imag(T), phi_up_i=th["phi_up_i"], phi_dn_i=th["phi_dn_i"])
            return p
        phis = mf_orbitals(th)
        p = {"T": jnp.real(T), "a": a, "phi_up": jnp.real(phis[0]), "phi_dn": jnp.real(phis[1])}
        if cplx:
            p.update(Ti=jnp.imag(T), phi_up_i=jnp.imag(phis[0]), phi_dn_i=jnp.imag(phis[1]))
        return p
    def dA_parts(th, ddir="x", m=0):
        """A = 0 only: first-order change of the builder output for a uniform twist A along ddir at FIXED theta.
        Returns dict(T=dT (n+1, 2, N, N) complex, phi_up=dphi_up, phi_dn=dphi_dn (N, m) complex), i.e. T(A) = T + A dT + O(A^2),
        span phi(A) = span (phi + A dphi) + O(A^2). dphi from first-order perturbation theory over occupied-unoccupied pairs only
        (gauge invariant; jax's eigh jvp would divide by zero for degenerate occupied levels)."""
        assert A == 0.0 and not phifree, "dA_parts: build at A = 0 with phi_MF from eigh"
        hd = dict(apbcx=apbcx, apbcy=apbcy, deriv=True, ddir=ddir)
        D1 = hopping(Lx, Ly, 0.0, 0.0, **hd); D2 = hopping(Lx, Ly, 1.0, 0.0, **hd) - D1; D3 = hopping(Lx, Ly, 0.0, 1.0, **hd) - D1
        if m:   # transverse modulation A_ddir(r_perp) = A cos(2 pi m r_perp / L_perp), bond-midpoint weights per hopping class
            from vafqmc_rho import mod_matrix
            f1 = mod_matrix(Lx, Ly, 0.0, 0.0, apbcx, apbcy, ddir, m); f2 = mod_matrix(Lx, Ly, 1.0, 0.0, apbcx, apbcy, ddir, m)
            f3 = mod_matrix(Lx, Ly, 0.0, 1.0, apbcx, apbcy, ddir, m)
            D2 = hopping(Lx, Ly, 1.0, 0.0, **hd) * f2 - D1 * f1     # nn elements: f2 = f1 (same bond) -> cancel, as K2 = hopping(1,0) - K1
            D3 = hopping(Lx, Ly, 0.0, 1.0, **hd) * f3 - D1 * f1
            D1 = D1 * f1
        D1, D2, D3 = map(jnp.asarray, (D1, D2, D3))
        t, t2, t3 = th["alpha"][0], th["alpha"][1], th["alpha"][2]
        h = tau * jax.nn.softmax(th["w"]); hp = jnp.concatenate([jnp.zeros(1), h])
        ts = jnp.concatenate([(hp[1:] + hp[:-1]) / 2, h[-1:] / 2])
        dH = t * D1 + t2 * D2 + t3 * D3                                    # field terms do not depend on A
        dT = ts[:, None, None, None] * jnp.broadcast_to(dH, (2, N, N))[None]
        t2o, t3o = th["alpha0"][0], th["alpha0"][1]; dH0 = D1 + t2o * D2 + t3o * D3; dph = []
        for s, m in ((1.0, Nup), (-1.0, Ndn)):
            e, v = jnp.linalg.eigh(K1 + t2o * K2 + t3o * K3 + jnp.diag(field(s, th, "0") + noise))
            occ, un = v[:, :m], v[:, m:]
            X = (un.conj().T @ dH0 @ occ) / (e[None, :m] - e[m:, None])
            dph.append(un @ X)
        return {"T": dT, "phi_up": dph[0], "phi_dn": dph[1]}
    def phi_gap(th):   # min over spins of the phi_MF level gap e[m] - e[m-1] (A as built; twist: of the A-Hamiltonian)
        if phifree or "alpha0" not in th: return None
        t2o, t3o = th["alpha0"][0], th["alpha0"][1]; g = []
        for s, m in ((1.0, Nup), (-1.0, Ndn)):
            e = np.linalg.eigvalsh(np.asarray(K1 + t2o * K2 + t3o * K3 + jnp.diag(field(s, th, "0") + noise)))
            g.append(float(e[m] - e[m - 1]))
        return min(g)
    build.phi_gap = phi_gap
    def phi_occ(th):   # occupied subspaces (lowest m per spin) of the phi_MF Hamiltonian at A as built (None for phifree)
        if phifree or "alpha0" not in th: return None
        t2o, t3o = th["alpha0"][0], th["alpha0"][1]
        return [np.linalg.eigh(np.asarray(K1 + t2o * K2 + t3o * K3 + jnp.diag(field(s, th, "0") + noise)))[1][:, :m]
                for s, m in ((1.0, Nup), (-1.0, Ndn))]
    build.phi_occ = phi_occ
    build.phi_diag = phi_diag
    build.dA = dA_parts
    if adiab:
        print(f"phi_MF adiabatic selection at A={A}: (min overlap, = lowest orbitals) per spin {phi_diag(theta0)}", flush=True)
    return theta0, build
