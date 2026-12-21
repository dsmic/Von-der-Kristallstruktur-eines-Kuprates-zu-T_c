"""Variational linear response of the twist energy with a configuration-dependent phase (called from nqs_sbp.py --phaseresp).

psi_A(x) = psi0(x) exp(i A Phi(x)), Phi real. |psi_A|^2 = |psi0|^2, so the twisted energy is an average over psi0 samples:
  E(A) = < sum_conn r exp(i A kappa) >,  r = <x|H(0)|x'> psi0(x')/psi0(x),  kappa = D + Phi(x') - Phi(x),
D = x-displacement of the hopping electron (all bonds: t, t', t''). To O(A^2), with Phi = sum_a c_a P_a:
  E(A) - E(0) = -(A^2/2) [S_DD + 2 c.S_DP + c.S_PP.c],  S_.. = Re < sum_conn r (.)(.) >
  rho = (E(A)-E(0)) / (2 N A^2):  frozen (c=0): -S_DD/(4N) (= kin_x/4 for nn hopping only);  optimal c* = -S_PP^-1 S_DP:
  rho_opt = -(S_DD - S_DP.S_PP^-1.S_DP)/(4N)  <= frozen  (upper bound on the true D within this Phi family).
Features P_a: odd-in-x parts O(x) - O(Mx) (M: mirror x -> -x) of translation-invariant few-body operators:
  DH_R = sum_i D_i H_{i+R} (doublon-holon), HSSx_R / HSSy_R = sum_i H_i Sz_{i+R} Sz_{i+R+e} (hole - spin bond).
Fermion ordering assumed: orbital = site + Ns * spin_block (checked via S_DD vs kin_x for nn hopping).
"""
import json
import time

import jax.numpy as jnp
import numpy as np


FEAT = "2"   # "2": DH, HSSx, HSSy;  "3": + Hs, Ds, three-body H_i H_{i+R} s_{i+R'} (|R|,|R'| <= R3)
R3 = 2


def features(x, Lx, Ly):
    """x: (B, 2Ns) occupations -> (B, F) raw translation-invariant features"""
    B = x.shape[0]; Ns = Lx * Ly
    nu = x[:, :Ns].reshape(B, Ly, Lx); nd = x[:, Ns:].reshape(B, Ly, Lx)
    Dm, Hm, Sz = nu * nd, (1 - nu) * (1 - nd), 0.5 * (nu - nd)
    sm = nu + nd - 2 * Dm                                            # singlon density
    out = []
    sh2 = lambda F, rx, ry: np.roll(np.roll(F, -ry, 1), -rx, 2)
    if FEAT == "3":
        rr = [(rx, ry) for ry in range(Ly) for rx in range(Lx)
              if min(rx, Lx - rx) + min(ry, Ly - ry) <= R3 and (rx, ry) != (0, 0)]
        for rx, ry in [(u, v) for v in range(Ly) for u in range(Lx)]:
            out.append((Hm * sh2(sm, rx, ry)).sum((1, 2)))
            out.append((Dm * sh2(sm, rx, ry)).sum((1, 2)))
        for k, (ax, ay) in enumerate(rr):
            for bx, by in rr[k:]:
                out.append((Hm * sh2(Hm, ax, ay) * sh2(sm, bx, by)).sum((1, 2)))
                out.append((Hm * sh2(sm, ax, ay) * sh2(sm, bx, by)).sum((1, 2)))
    Szx, Szy = Sz * np.roll(Sz, -1, 2), Sz * np.roll(Sz, -1, 1)     # Sz_j Sz_{j+e}
    for ry in range(Ly):
        for rx in range(Lx):
            sh = lambda F: np.roll(np.roll(F, -ry, 1), -rx, 2)       # F_{i+R}
            out.append((Dm * sh(Hm)).sum((1, 2)))
            out.append((Hm * sh(Szx)).sum((1, 2)))
            out.append((Hm * sh(Szy)).sum((1, 2)))
    return np.stack(out, 1)


def mirror(x, Lx, Ly):
    Ns = Lx * Ly; B = x.shape[0]
    X = x.reshape(B, 2, Ly, Lx)
    return X[..., (-np.arange(Lx)) % Lx].reshape(B, 2 * Ns)


def run(vs, H, a, Lx, Ly):
    t0 = time.time(); Ns = Lx * Ly; N = Ns
    xs = np.arange(2 * Ns) % Ns % Lx
    # collect samples
    S = []
    while sum(s.shape[0] for s in S) < a.neval:
        S.append(np.asarray(vs.sample()).reshape(-1, 2 * Ns))
    S = np.concatenate(S)[:a.neval]
    nb = 16; bs = len(S) // nb
    acc = []; dump = dict(x=[], xp=[], r=[], D=[])
    for b in range(nb):
        X = S[b * bs:(b + 1) * bs]
        sDD = 0.0; sDP = 0.0; sPP = 0.0; jD = 0.0; e0 = 0.0
        for k in range(0, bs, a.prchunk):
            x = X[k:k + a.prchunk]; B = len(x)
            xp, mel = H.get_conn_padded(jnp.asarray(x))
            xp = np.asarray(xp); mel = np.asarray(mel); C = xp.shape[1]
            lx = np.asarray(vs.log_value(jnp.asarray(x)))
            lxp = np.asarray(vs.log_value(jnp.asarray(xp.reshape(-1, 2 * Ns)))).reshape(B, C)
            r = mel * np.exp(lxp - lx[:, None]); r[mel == 0] = 0.0
            diff = xp - x[:, None, :]                                 # +1: occupied in x', -1: occupied in x
            pos_new = (diff == 1) @ xs; pos_old = (diff == -1) @ xs   # one hop -> single entries
            D = ((pos_old - pos_new + Lx // 2) % Lx) - Lx // 2       # position in x minus position in x' (min. image)
            D = np.where(np.abs(diff).sum(2) == 2, D, 0)            # diagonal / padded: 0
            P = (lambda y: np.zeros((len(y), 1))) if FEAT == "0" else \
                (lambda y: features(y, Lx, Ly) - features(mirror(y, Lx, Ly), Lx, Ly))
            Px = P(x); Pxp = P(xp.reshape(-1, 2 * Ns)).reshape(B, C, -1)
            dP = Pxp - Px[:, None, :]
            rr = r.real
            if a.prdump:
                dump['x'].append(x.astype(np.int8)); dump['xp'].append(xp.astype(np.int8))
                dump['r'].append(r.astype(np.complex64)); dump['D'].append(D.astype(np.int8))
            sDD += (rr * D ** 2).sum(); jD += (r * D).sum(); e0 += r.sum()
            sDP += np.einsum("bc,bc,bcf->f", rr, D, dP)
            sPP += np.einsum("bc,bcf,bcg->fg", rr, dP, dP)
        acc.append((sDD / bs, sDP / bs, sPP / bs, jD / bs, e0 / bs))
        print(f"phaseresp block {b + 1}/{nb} ({time.time() - t0:.0f}s)", flush=True)

    def rho(blocks):
        sDD = np.mean([q[0] for q in blocks]); sDP = np.mean([q[1] for q in blocks], 0)
        sPP = np.mean([q[2] for q in blocks], 0)
        keep = np.abs(np.diag(sPP)) > 1e-10                          # drop features that never change in a hop
        Pm = sPP[np.ix_(keep, keep)]; v = sDP[keep]
        if not keep.any():
            return -sDD / (4 * N), -sDD / (4 * N), 0
        w, U_ = np.linalg.eigh(-Pm)                                  # -S_PP positive semidefinite
        ok = w > 1e-8 * w.max()
        gain = ((U_[:, ok].T @ v) ** 2 / w[ok]).sum()               # -S_DP.S_PP^-1.S_DP >= 0
        return -sDD / (4 * N), -(sDD + gain) / (4 * N), int(ok.sum())

    rf, ro, nf = rho(acc)
    jk = np.array([rho(acc[:i] + acc[i + 1:])[:2] for i in range(nb)])
    err = np.sqrt((nb - 1) * ((jk - jk.mean(0)) ** 2).mean(0))
    res = dict(tag=a.tag, Lx=Lx, Ly=Ly, U=a.U, tp=a.tp, tpp=a.tpp, init=a.init, nsamp=int(len(S)),
               rho_frozen=float(rf), drho_frozen=float(err[0]), rho_opt=float(ro), drho_opt=float(err[1]), nfeat=nf,
               J_im=float(np.mean([q[3] for q in acc]).imag), J_re=float(np.mean([q[3] for q in acc]).real),
               E_hop=float(np.mean([q[4] for q in acc]).real), time=time.time() - t0)
    print(json.dumps(res), flush=True)
    open(a.tag + "_phaseresp.json", "w").write(json.dumps(res))
    if a.prdump:
        np.savez(a.tag + "_prdump.npz", Lx=Lx, Ly=Ly, **{k: np.concatenate(v) for k, v in dump.items()})
