import numpy as np
def rho(Lx,Ly,phx,phy,N,tp,tpp,d='x'):
    kx=(2*np.pi*np.arange(Lx)+phx)/Lx; ky=(2*np.pi*np.arange(Ly)+phy)/Ly
    KX,KY=np.meshgrid(kx,ky,indexing='ij')
    e=-2*(np.cos(KX)+np.cos(KY))-4*tp*np.cos(KX)*np.cos(KY)-2*tpp*(np.cos(2*KX)+np.cos(2*KY))
    if d=='x': exx=2*np.cos(KX)+4*tp*np.cos(KX)*np.cos(KY)+8*tpp*np.cos(2*KX)
    else: exx=2*np.cos(KY)+4*tp*np.cos(KX)*np.cos(KY)+8*tpp*np.cos(2*KY)
    o=np.argsort(e.ravel(),kind='stable')[:N]; return 2*exx.ravel()[o].sum()/(4*Lx*Ly)
print("12x6 PBC t'=0 31: x %.4f y %.4f"%(rho(12,6,0,0,31,0,0),rho(12,6,0,0,31,0,0,'y')))
print("12x6 PBC t'=-0.2 31: x %.4f"%(rho(12,6,0,0,31,-0.2,0)))
print("12x6 PBC Hg 31: x %.4f y %.4f"%(rho(12,6,0,0,31,-0.19,0.18),rho(12,6,0,0,31,-0.19,0.18,'y')))
print("TL t'=0 n=0.86: %.4f"%rho(600,600,0,0,int(0.43*360000),0,0))
