"""Example of notes/tutorial_steifigkeit.md (seconds, numpy only): uniform and transverse stiffness of a metal and of a d-wave superconductor in mean field,
same band (t' = -0.2, n = 0.875), T = 0; and the conversion of a penetration depth into a stiffness. Usage: python code/tut_steifigkeit.py"""
import os, sys, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from bdg_rhoT_q import kt, mu_for
LAM = (12, 24, 48, 96, 240)
def table(D0, L=960, ts=(.3, .2), tp=-.2, n=.875):
    mu = mu_for(n, L, ts, tp, D0); r = [kt(L, ts, tp, mu, D0, L // l) for l in LAM]; r2 = [kt(L, ts, tp, mu, D0, -(L // l)) for l in LAM]   # average of +q and -q
    return r[0][0] / 4, [(a[1] + b[1]) / 8 for a, b in zip(r, r2)]
def J_from_lambda(lam_nm, d_A=9.5129, t_eV=.461):   # J = hbar^2 d / (4 mu0 e^2 lambda^2) per CuO2 plane, in units of t
    hbar, mu0, e = 1.054571817e-34, 1.25663706212e-6, 1.602176634e-19
    return hbar ** 2 * d_A * 1e-10 / (4 * mu0 * e ** 2 * (lam_nm * 1e-9) ** 2) / (t_eV * e)
if __name__ == "__main__":
    print("stiffness in units of t          uniform | transverse, wavelength of the field " + "  ".join(f"{l:6d}" for l in LAM))
    for name, D0 in (("metal (no gap)", 1e-6), ("superconductor, max. gap 0.24", .059), ("superconductor, max. gap 0.80", .2)):
        u, t = table(D0); print(f"{name:32s} {u:.3f}   |" + " " * 39 + "  ".join(f"{x:+.3f}" for x in t))
    for lam, w in ((176, "Tc = 74 K, underdoped"), (155, "Tc = 97 K, optimal, interpolated")): print(f"Hg1201: lambda = {lam} nm ({w}) -> J = {J_from_lambda(lam):.4f} t = {J_from_lambda(lam) * 5350:.0f} K")
