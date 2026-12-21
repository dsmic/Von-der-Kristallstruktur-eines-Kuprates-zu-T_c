# d-wave BCS quasiparticle depletion of rho_s(T) on the Hg1201 lattice (t'=-0.19, t''=0.18, n=7/8), units of t
import numpy as np
from scipy.optimize import brentq
L = 800; k = 2*np.pi*(np.arange(L)+0.5)/L; kx, ky = np.meshgrid(k, k, indexing='ij')
tp, tpp = -0.19, 0.18
e = -2*(np.cos(kx)+np.cos(ky)) - 4*tp*np.cos(kx)*np.cos(ky) - 2*tpp*(np.cos(2*kx)+np.cos(2*ky))
vx = 2*np.sin(kx) + 4*tp*np.sin(kx)*np.cos(ky) + 4*tpp*np.sin(2*kx)
exx = 2*np.cos(kx) + 4*tp*np.cos(kx)*np.cos(ky) + 8*tpp*np.cos(2*kx)
mu = np.sort(e.ravel())[int(L*L*7/16)]; xi = e - mu; dk = 0.5*(np.cos(kx)-np.cos(ky))
def rho(T, D):
    E = np.sqrt(xi**2 + (D*dk)**2); nk = 0.5*(1 - xi/E*np.tanh(E/(2*T)))
    mdf = 1/(4*T*np.cosh(E/(2*T))**2)
    return (nk*exx).mean()/2 - (mdf*vx**2).mean()/2
for D0 in (0.06, 0.08, 0.10):
    r0 = rho(1e-4, D0); Ts = np.array([0.005, 0.01, 0.015, 0.02])
    dep = np.array([r0 - rho(T, D0) for T in Ts])
    print(f"Delta0={D0}: rho_BCS(0)={r0:.4f}  depletion slope s=-drho/dT at T=.005..0.02: {np.round(dep/Ts,3)}")
