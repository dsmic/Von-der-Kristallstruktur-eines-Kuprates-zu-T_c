"""Exact U=0 reference for the square-lattice Hubbard model (Lx x Ly, PBC).

H = -t sum (c+_i c_j + h.c.) - mu sum n_i,  eps_k = -2t(cos kx + cos ky) - mu

Conventions as in Paiva et al. PRB 69, 184501 (2004):
  j_x(l) = i t sum_s (c+_{l+x} c_l - c+_l c_{l+x})
  Lambda_xx(q) = sum_l int_0^beta dtau e^{iql} <j_x(l,tau) j_x(0,0)>
               = (1/N) sum_{k,s} 4t^2 sin^2(kx - qx/2) [f(e_{k-q}) - f(e_k)] / (e_k - e_{k-q})
  <-k_x> = (1/N) sum_l t sum_s <c+_{l+x}c_l + h.c.>  (kinetic energy per site on x bonds, sign flipped)
  rho_s = (Lambda_L - Lambda_T)/4,  KT: rho_s = 2T/pi

Also: n, double occupancy (= (n/2)^2), on-site pair structure factor P_s.
"""
import argparse
import json

import numpy as np


def fermi(e, beta):
    return 0.5 * (1.0 - np.tanh(0.5 * beta * e))


def dfermi_ratio(e1, e0, beta):
    """[f(e0) - f(e1)] / (e1 - e0), with the -f'(e) limit."""
    d = e1 - e0
    f0, f1 = fermi(e0, beta), fermi(e1, beta)
    out = np.empty_like(d)
    small = np.abs(d) < 1e-10
    out[~small] = (f0[~small] - f1[~small]) / d[~small]
    em = e0[small]
    out[small] = beta * fermi(em, beta) * (1 - fermi(em, beta))
    return out


def reference(Lx, Ly, beta, mu, t=1.0):
    kx = 2 * np.pi * np.arange(Lx) / Lx
    ky = 2 * np.pi * np.arange(Ly) / Ly
    KX, KY = np.meshgrid(kx, ky, indexing="ij")
    N = Lx * Ly
    eps = lambda a, b: -2 * t * (np.cos(a) + np.cos(b)) - mu
    e = eps(KX, KY)
    f = fermi(e, beta)
    n = 2 * f.sum() / N
    kin_x = 2 * (2 * t * np.cos(KX) * f).sum() / N   # <-k_x>

    def lam(qx, qy):
        eq = eps(KX - qx, KY - qy)
        v2 = 4 * t**2 * np.sin(KX - qx / 2) ** 2
        return 2 * (v2 * dfermi_ratio(e, eq, beta)).sum() / N

    # Lambda_xx on the full q grid
    lam_grid = np.array([[lam(qx, qy) for qy in ky] for qx in kx])
    LamL = lam_grid[1 % Lx, 0]
    LamT = lam_grid[0, 1 % Ly]
    # pair structure factor P_s = <D+D + DD+>, D+ = N^-1/2 sum_i c+_iu c+_id
    # free fermions: <D+D> = (1/N) sum_k f_k^2 ; <DD+> = (1/N) sum_k (1-f_k)^2
    Ps = ((f**2).sum() + ((1 - f) ** 2).sum()) / N
    return dict(Lx=Lx, Ly=Ly, beta=beta, mu=mu, n=n, docc=(n / 2) ** 2, kin_x=kin_x,
                LamL=LamL, LamT=LamT, rho_s=(LamL - LamT) / 4, Ps=Ps,
                lam_grid=lam_grid.tolist())


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--Lx", type=int, default=8)
    p.add_argument("--Ly", type=int, default=8)
    p.add_argument("--beta", type=float, default=4.0)
    p.add_argument("--mu", type=float, default=-0.5)
    a = p.parse_args()
    r = reference(a.Lx, a.Ly, a.beta, a.mu)
    print(json.dumps({k: v for k, v in r.items() if k != "lam_grid"}, indent=1))
