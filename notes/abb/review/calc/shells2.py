import numpy as np
from shells import levels
for (Lx,Ly,phx,phy,N,tp,tpp,lab) in [(12,12,0,0,63,-0.2,0,"Rende 12x12 PBC d=1/8"),(12,12,np.pi,np.pi,63,-0.2,0,"12x12 AP/AP 63"),(16,16,0,0,112,-0.2,0,"16x16 PBC 1/8"),
  (12,12,np.pi,np.pi,64,-0.2,0,"12x12 AP/AP 64 Xu"),(8,8,0,0,28,-0.2,0,"8x8 PBC 1/8"),(16,16,np.pi,np.pi,108,-0.19,0.18,"16x16 AP/AP 108 Hg"),(16,16,np.pi,np.pi,112,-0.19,0.18,"16x16 AP/AP 112 Hg"),(16,16,0,np.pi,110,-0.19,0.18,"16x16 P/AP 110 Hg"),(14,14,np.pi,np.pi,84,-0.19,0.18,"14x14 AP/AP 84 Hg"),(14,14,np.pi,np.pi,86,-0.19,0.18,"14x14 AP/AP 86")]:
    e=levels(Lx,Ly,phx,phy,tp,tpp)
    print(f"{lab:24s} n={2*N/(Lx*Ly):.3f} gap={e[N]-e[N-1]:.3f} topdeg={np.sum(abs(e-e[N-1])<1e-9)} lowdeg_at_next={np.sum(abs(e-e[N])<1e-9)}")
