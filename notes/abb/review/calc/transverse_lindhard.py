# 14.12.2026: free-fermion transverse static current response on L x L (PBC), Lindhard sum, q = (0, 2pi m/L), A along x.
# ratio R = Lambda_para,T(q) / D_dia ; metal: R -> 1 (no transverse stiffness) only if q*L >> 1 or T > level spacing.
import numpy as np
tp, tpp = -0.19, 0.18
def eps(kx, ky): return -2*(np.cos(kx)+np.cos(ky)) - 4*tp*np.cos(kx)*np.cos(ky) - 2*tpp*(np.cos(2*kx)+np.cos(2*ky))
def vx(kx, ky):  # d eps/d kx
    return 2*np.sin(kx) + 4*tp*np.sin(kx)*np.cos(ky) + 4*tpp*np.sin(2*kx)
def kxx(kx, ky):  # d2 eps / d kx2 (diamagnetic)
    return 2*np.cos(kx) + 4*tp*np.cos(kx)*np.cos(ky) + 8*tpp*np.cos(2*kx)
def ratio(L, m, n=0.875, T=0.0):
    k = 2*np.pi*np.arange(L)/L; KX, KY = np.meshgrid(k, k, indexing="ij"); e = eps(KX, KY)
    mu = np.sort(e.ravel())[int(n/2*L*L)-1] + 1e-9 if T == 0 else np.sort(e.ravel())[int(n/2*L*L)-1]
    f = (e <= mu).astype(float) if T == 0 else 1/(1+np.exp((e-mu)/T))
    q = 2*np.pi*m/L; e2 = eps(KX, KY+q); f2 = (e2 <= mu).astype(float) if T == 0 else 1/(1+np.exp((e2-mu)/T))
    v = vx(KX, KY+q/2)   # x-velocity vertex at k + q/2 (q along y)
    de = e2 - e; num = f - f2
    with np.errstate(divide="ignore", invalid="ignore"):
        chi = np.where(np.abs(de) > 1e-10, num/de, -f*(1-f)/T if T > 0 else 0.0)
    lam = -(v**2 * chi).sum()           # paramagnetic
    dia = (kxx(KX, KY) * f).sum()
    return lam/dia
for L in (12, 24, 48, 96, 192):
    print(L, "T=0: m=1 %.3f m=2 %.3f | T=0.05: m=1 %.3f | T=0.1: m=1 %.3f" % (ratio(L,1), ratio(L,2), ratio(L,1,T=0.05), ratio(L,1,T=0.1)))
