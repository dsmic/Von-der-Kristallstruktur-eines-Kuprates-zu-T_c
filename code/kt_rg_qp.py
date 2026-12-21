"""KT renormalisation with a temperature-dependent bare stiffness rho_b(T) (frozen d-wave gap, thermal quasiparticles,
k-space BdG, same model/units as dwave_phase_mc.py) -> T_KT and c_d = T_KT / rho(0).
RG (XY normalisation, K = rho/T, jump K = 2/pi): dK/dl = -4 pi^3 K^2 y^2, dy/dl = (2 - pi K) y,
K0 = rho_b(T)/T, y0 = exp(-kappa * rho_b(T) / T); kappa calibrated so that constant rho gives T_KT = 0.893 rho (XY).
Usage: python kt_rg_qp.py [--Db 0.05] [--kappa_scale 1.0]"""
import sys, numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import brentq
args = sys.argv[1:]; ks = 1.0
if "--kappa_scale" in args:
    i = args.index("--kappa_scale"); ks = float(args[i + 1]); del args[i:i + 2]
sys.argv = ["x", "64", "0.1", "/tmp/x"] + args
exec(open("dwave_phase_mc.py").read().split("# ---------- real space")[0])

def flows_to_order(K0, y0):
    ev = lambda l, v: v[1] - 1.0; ev.terminal = True   # y grows to O(1): disordered
    s = solve_ivp(lambda l, v: [-4 * np.pi ** 3 * v[0] ** 2 * v[1] ** 2, (2 - np.pi * v[0]) * v[1]], (0, 200), [K0, y0],
                  events=ev, rtol=1e-9, atol=1e-14)
    return s.status == 0 and s.y[0, -1] > 2 / np.pi

def Tkt(rho_of_T, kappa, lo, hi):
    f = lambda T: 1.0 if flows_to_order(rho_of_T(T) / T, np.exp(-kappa * rho_of_T(T) / T)) else -1.0
    for _ in range(40):
        m = 0.5 * (lo + hi)
        if f(m) > 0: lo = m
        else: hi = m
    return 0.5 * (lo + hi)

kappa = brentq(lambda k: Tkt(lambda T: 1.0, k, 0.5, 1.5) - 0.893, 1.0, 8.0) * ks
r0 = rho_uniform(0)
from functools import lru_cache
rb = lru_cache(None)(lambda T: rho_uniform(round(T, 6)))
Tc = Tkt(rb, kappa, 0.005, 0.2)
print(f"Db={Db} Delta0={4*Db:.3f} kappa={kappa:.3f} (pi^2/2={np.pi**2/2:.3f}) rho(0)={r0:.4f} T_KT={Tc:.4f} c_d={Tc/r0:.3f} "
      f"rho_b(Tc)/rho0={rb(Tc)/r0:.3f}  2Delta0/Tc={8*Db/Tc:.2f}")
