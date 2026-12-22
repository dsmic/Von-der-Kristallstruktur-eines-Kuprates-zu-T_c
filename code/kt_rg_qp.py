"""T_c of a two-dimensional d-wave superconductor from its stiffness and gap: c_d = T_KT / rho(0). Guide: notes/tutorial_dwelle.md.

Effective model: electrons with hopping t_eff (band t'/t, t''/t, filling n) and a frozen d-wave gap Delta_k = (Delta0/2)(cos kx - cos ky); on top the phase of
the order parameter. Step 1: thermal quasiparticles reduce the stiffness, rho_b(T) (mean field, k space). Step 2: Kosterlitz-Thouless renormalisation by vortices,
  dK/dl = -4 pi^3 K^2 y^2, dy/dl = (2 - pi K) y, K = rho/T, jump at K = 2/pi, K0 = rho_b(T)/T, y0 = exp(-kappa rho_b(T)/T),
kappa calibrated such that a temperature-independent rho gives the classical XY value T_KT = 0.893 rho.

Usage: python code/kt_rg_qp.py --rho 0.046 [--gap 0.0846]     stiffness and gap in units of t (0.0846 t = 39 meV, ARPES Hg1201); t_eff = rho / rho(0)
       python code/kt_rg_qp.py --Db 0.05                      gap parameter in units of t_eff, Delta0 = 4 Db (old interface)"""
import argparse
from functools import lru_cache
import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import brentq


def flows_to_order(K0, y0):
    ev = lambda l, v: v[1] - 1.0; ev.terminal = True   # y grows to O(1): disordered
    s = solve_ivp(lambda l, v: [-4 * np.pi ** 3 * v[0] ** 2 * v[1] ** 2, (2 - np.pi * v[0]) * v[1]], (0, 200), [K0, y0], events=ev, rtol=1e-9, atol=1e-14)
    return s.status == 0 and s.y[0, -1] > 2 / np.pi


def flow(K0, kappa, lmax=200):
    """stiffness against the size of the vortex pairs included: l = ln(r / r_core), K(l) = rho(l) / T; stops where the vortices proliferate (K -> 0)"""
    ev = lambda l, v: v[1] - 1.0; ev.terminal = True
    s = solve_ivp(lambda l, v: [-4 * np.pi ** 3 * v[0] ** 2 * v[1] ** 2, (2 - np.pi * v[0]) * v[1]], (0, lmax), [K0, np.exp(-kappa * K0)], events=ev, rtol=1e-9, atol=1e-14, max_step=.5)
    return s.t, s.y[0], s.status == 0


def Tkt(rho_of_T, kappa, lo, hi):
    for _ in range(40):
        m = 0.5 * (lo + hi)
        if flows_to_order(rho_of_T(m) / m, np.exp(-kappa * rho_of_T(m) / m)): lo = m
        else: hi = m
    return 0.5 * (lo + hi)


@lru_cache(None)
def kappa_xy():   # vortex core energy such that constant rho = 1 gives T_KT = 0.893
    return brentq(lambda k: Tkt(lambda T: 1.0, k, 0.3, 1.57) - 0.893, 0.5, 8.0, xtol=1e-4)


class Band:
    """rho(T) of the uniform d-wave state in units of t_eff (twist A on the electrons, finite difference of the BdG free energy)"""
    def __init__(self, Db, n=0.86, tp=-0.19, tpp=0.18):
        self.Db, self.tp, self.tpp = Db, tp, tpp
        k = 2 * np.pi * np.arange(256) / 256; X, Y = np.meshgrid(k, k, indexing="ij"); lo, hi = -4.0, 4.0
        for _ in range(60):
            m = 0.5 * (lo + hi); xi = self.eps(X, Y) - m; E = np.hypot(xi, self.gap(X, Y))
            if 1 - np.mean(xi / E) < n: lo = m
            else: hi = m
        self.mu = 0.5 * (lo + hi)
        T = np.array([0.004, 0.006, 0.008]) * max(1.0, Db / 0.05) ** 0.5   # rho(0) from T -> 0 (linear: d-wave nodes); exactly at T = 0 the finite difference jumps when a k point hits a node
        self.rho0 = float(np.polyfit(T, [self.rho(t, 2048) for t in T], 1)[1])

    def eps(self, x, y):
        return -2 * (np.cos(x) + np.cos(y)) - 4 * self.tp * np.cos(x) * np.cos(y) - 2 * self.tpp * (np.cos(2 * x) + np.cos(2 * y))

    def gap(self, x, y):
        return 2 * self.Db * (np.cos(x) - np.cos(y))

    @lru_cache(None)
    def rho(self, T, Lk=512):
        k = 2 * np.pi * np.arange(Lk) / Lk; X, Y = np.meshgrid(k, k, indexing="ij"); d2 = self.gap(X, Y) ** 2; h = 1e-3

        def Om(A):
            x1 = self.eps(X + A, Y) - self.mu; x2 = self.eps(-X + A, -Y) - self.mu; s, d = 0.5 * (x1 + x2), 0.5 * (x1 - x2); E = np.sqrt(s ** 2 + d2)
            return np.sum(-T * np.logaddexp(0, -(d + E) / T) - T * np.logaddexp(0, -(d - E) / T) + x2)
        return (Om(h) - 2 * Om(0) + Om(-h)) / h ** 2 / (4 * Lk * Lk)


def solve(Db, kappa_scale=1.0, **band):
    b = Band(Db, **band); r = lambda T: b.rho(round(T, 6)); T = Tkt(r, kappa_xy() * kappa_scale, 0.005, 0.35)
    lo, hi = 0.005, 0.6                                # without vortices: rho_b(T) = 2 T / pi
    for _ in range(40):
        m = 0.5 * (lo + hi)
        if r(m) > 2 * m / np.pi: lo = m
        else: hi = m
    return dict(rho0=b.rho0, T=T, c=T / b.rho0, c_qp=0.5 * (lo + hi) / b.rho0, band=b)


def from_stiffness(rho, gap=39 / 461, **kw):
    """stiffness and gap in units of t -> t_eff (self-consistent: rho = rho(0) t_eff), c_d, T_c / t"""
    te = rho / 0.254
    for _ in range(4):
        s = solve(gap / te / 4, **kw); te = rho / s["rho0"]
    return dict(s, teff=te, Tc=s["c"] * rho)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--rho", type=float, default=None, help="stiffness rho(0) in units of t"); p.add_argument("--gap", type=float, default=39 / 461, help="maximal gap Delta0 in units of t (default 39 meV)")
    p.add_argument("--t", type=float, default=5350.0, help="hopping t in K, for T_c"); p.add_argument("--Db", type=float, default=0.05, help="gap parameter in units of t_eff (Delta0 = 4 Db), used without --rho")
    p.add_argument("--n", type=float, default=0.86, help="filling"); p.add_argument("--tp", type=float, default=-0.19, help="t'/t"); p.add_argument("--tpp", type=float, default=0.18, help="t''/t")
    p.add_argument("--kappa_scale", type=float, default=1.0, help="vortex core energy relative to the XY calibration")
    a = p.parse_args(); kw = dict(kappa_scale=a.kappa_scale, n=a.n, tp=a.tp, tpp=a.tpp)
    if a.rho is None:
        s = solve(a.Db, **kw); b = s["band"]
        print(f"Db={a.Db} Delta0={4 * a.Db:.3f} kappa={kappa_xy() * a.kappa_scale:.3f} rho(0)={s['rho0']:.4f} T_KT={s['T']:.4f} c_d={s['c']:.3f} (quasiparticles only {s['c_qp']:.3f}) "
              f"rho_b(Tc)/rho0={b.rho(round(s['T'], 6)) / s['rho0']:.3f}  2Delta0/Tc={8 * a.Db / s['T']:.2f}")
    else:
        s = from_stiffness(a.rho, a.gap, **kw)
        print(f"rho = {a.rho} t, Delta0 = {a.gap:.4f} t -> t_eff = {s['teff']:.3f} t, Delta0/t_eff = {a.gap / s['teff']:.2f}")
        print(f"c_d = {s['c']:.3f}  (quasiparticles only, no vortices: {s['c_qp']:.3f};  s wave / XY: 0.893)\nT_c = {s['Tc']:.4f} t = {s['Tc'] * a.t:.0f} K   2 Delta0/T_c = {2 * a.gap / s['Tc']:.1f}")
