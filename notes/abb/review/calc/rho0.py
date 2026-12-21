import numpy as np
tp,tpp=-0.19,0.18
def exx(kx,ky):  # d^2 eps/dkx^2, eps=-2(cx+cy)-4tp cx cy -2tpp(cos2kx+cos2ky)
    return 2*np.cos(kx)+4*tp*np.cos(kx)*np.cos(ky)+8*tpp*np.cos(2*kx)
def eps(kx,ky): return -2*(np.cos(kx)+np.cos(ky))-4*tp*np.cos(kx)*np.cos(ky)-2*tpp*(np.cos(2*kx)+np.cos(2*ky))
def rho(Lx,Ly,phx,phy,N):
    kx=(2*np.pi*np.arange(Lx)+phx)/Lx; ky=(2*np.pi*np.arange(Ly)+phy)/Ly
    KX,KY=np.meshgrid(kx,ky,indexing='ij'); e=eps(KX,KY).ravel(); o=np.argsort(e)[:N]
    return 2*exx(KX,KY).ravel()[o].sum()/(4*Lx*Ly)
L=600
for n in (0.844,0.86,0.875,0.889):
    print("TL n=%.3f rho0_x=%.4f"%(n,rho(L,L,0,0,int(round(n*L*L/2)))))
print("16x8 APBC-y 54: x %.4f"%rho(16,8,0,np.pi,54))
print("12x6 PBC 31: x %.4f"%rho(12,6,0,0,31))
