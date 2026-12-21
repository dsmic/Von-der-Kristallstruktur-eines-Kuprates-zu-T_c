# Freie Schalenstruktur: Ist die Füllung N (pro Spin) eine geschlossene Schale? Dispersion wie nqs_sbp.py.
import numpy as np, sys
def levels(Lx,Ly,tp,tpp,phx=0,phy=0):
    kx=(2*np.pi*np.arange(Lx)+phx)/Lx; ky=(2*np.pi*np.arange(Ly)+phy)/Ly
    KX,KY=np.meshgrid(kx,ky,indexing="ij"); cx,cy=np.cos(KX),np.cos(KY)
    e=-2*(cx+cy)-4*tp*cx*cy-2*tpp*(2*cx**2-1+2*cy**2-1)
    o=np.argsort(e.ravel()); return e.ravel()[o],np.c_[KX.ravel()[o],KY.ravel()[o]]
for nm,Lx,Ly,tp,tpp,phy,N in [("16x8 Hg APBC-y",16,8,-0.19,0.18,np.pi,54),("12x6 Hg PBC",12,6,-0.19,0.18,0,31),
                               ("12x6 t'=0 PBC",12,6,0,0,0,31),("12x6 t'=-0.2 PBC",12,6,-0.2,0,0,31)]:
    e,k=levels(Lx,Ly,tp,tpp,0,phy)
    # Entartung des letzten besetzten / ersten leeren Niveaus
    tol=1e-9; last=e[N-1]; first=e[N]
    nlast=np.sum(np.abs(e-last)<tol); nocc_last=np.sum(np.abs(e[:N]-last)<tol)
    print(f"{nm:18s} N={N}: e_N={last:+.4f} (Niveau {nocc_last}/{nlast} besetzt)  e_N+1={first:+.4f}  Lücke={first-last:.4f}  "
          + ("GESCHLOSSEN" if nocc_last==nlast and first-last>tol else "OFFEN"))
    # Nachbarfüllungen für ±1
    print("    Niveaus um E_F:", " ".join(f"{x:+.3f}" for x in e[N-6:N+6]))
