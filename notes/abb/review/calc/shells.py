import numpy as np
def levels(Lx,Ly,phx,phy,tp,tpp):
    kx=(2*np.pi*np.arange(Lx)+phx)/Lx; ky=(2*np.pi*np.arange(Ly)+phy)/Ly
    KX,KY=np.meshgrid(kx,ky,indexing='ij'); cx,cy=np.cos(KX),np.cos(KY)
    e=-2*(cx+cy)-4*tp*cx*cy-2*tpp*(np.cos(2*KX)+np.cos(2*KY))
    return np.sort(e.ravel())
cases=[("10x5 AP-x? (j105)",10,5,np.pi,0,22),("10x10 AP-x",10,10,np.pi,0,44),("12x12 AP/AP",12,12,np.pi,np.pi,64),
("10x15 AP-x",10,15,np.pi,0,66),("16x8 AP-y",16,8,0,np.pi,54),("12x6 P/P",12,6,0,0,31),("9x9 AP/AP",9,9,np.pi,np.pi,36),("14x14 P-x/AP-y",14,14,0,np.pi,84)]
for tp,tpp,lab in [(-0.19,0.18,"Hg"),(0,0,"t'=0"),(-0.2,0,"Xu")]:
  print("==",lab)
  for name,Lx,Ly,phx,phy,N in cases:
    e=levels(Lx,Ly,phx,phy,tp,tpp); Ns=Lx*Ly
    gap=e[N]-e[N-1]; deg_top=np.sum(abs(e-e[N-1])<1e-9); 
    # mean level spacing near E_F within +-0.5
    ef=0.5*(e[N]+e[N-1]); win=np.sum(abs(e-ef)<0.5)
    print(f"{name:18s} n={2*N/Ns:.3f} gap={gap:.3f} topdeg={deg_top} levels within EF+-0.5: {win} (spacing ~{1.0/max(win,1):.3f})")
