"""Mean-field rho_T(q = 2 pi/Lx) / rho_a (current along y, A_y modulated along the long direction x) on Lx x Ly clusters in the VAFQMC protocol
(trained alpha0 of xb; bdg_rhoT_protocol.py), at the four points without pair momentum (PBC/APBC). Shows whether elongated cells of equal area help."""
import numpy as np
T=[(.222,.062),(.188,.111),(.25,.167),(.333,.125),(.344,.241),(.375,.056),(.389,.312),(.406,.352),(.438,.278),(.444,.031)]
T=T+[t[::-1] for t in T]
def build(Lx,Ly,tw,tp,tpp,af,mu,D0,m):
    N=Lx*Ly; h=np.zeros((N,N),complex); j=h.copy(); D=h.copy(); k=h.copy(); q=2*np.pi*m/Lx; tx,ty=2*np.pi*tw[0]/Lx,2*np.pi*tw[1]/Ly; w=np.round(2*np.array(tw))
    for x in range(Lx):
        for y in range(Ly):
            a=x+Lx*y
            for dx,dy,t,s in ((1,0,-1,1),(0,1,-1,-1),(1,1,-tp,0),(1,-1,-tp,0),(2,0,-tpp,0),(0,2,-tpp,0)):
                b=(x+dx)%Lx+Lx*((y+dy)%Ly); c=np.cos(q*(x+dx/2))*dy; g=t*np.exp(1j*(tx*dx+ty*dy))
                for M,f in ((h,1),(j,1j*c),(k,-c*c)): M[b,a]+=f*g; M[a,b]+=np.conj(f*g)
                if s:
                    p=s*D0*np.exp(1j*np.pi*(w[0]*(2*x+dx)/Lx+w[1]*(2*y+dy)/Ly)); D[a,b]+=p; D[b,a]+=p
    st=np.array([(-1)**(i%Lx+i//Lx) for i in range(N)])
    Z=np.zeros((N,N)); return np.block([[h+np.diag(af*st-mu),D],[D.conj().T,-h.T+np.diag(af*st+mu)]]),np.block([[j,Z],[Z,-j.T]]),np.block([[k,Z],[Z,-k.T]]),N
def K(*a):   # linear response d<J>/dA = <k> - 2 sum |<e|j|o>|^2/(Ee-Eo)
    H,J,Kd,N=build(*a); e,v=np.linalg.eigh(H); o,u=v[:,:N],v[:,N:]; Jm=u.conj().T@J@o
    r=np.trace(o.conj().T@Kd@o).real-2*np.sum(abs(Jm)**2/(e[N:,None]-e[None,:N])); return r/(N*(.5 if a[-1] else 1))/4
if __name__=="__main__":
    for D0 in (.059,.2,1e-7):
        for Lx,Ly in ((12,12),(18,8),(24,6),(24,12)):
            r=np.array([[K(Lx,Ly,t,-.186,.026,.151,-.724,D0,m) for m in (1,0)] for t in ((0,0),(-.5,0),(0,-.5),(-.5,-.5))])
            print(f"D0 {D0:.3f} {Lx}x{Ly}: "+"  ".join(f"{a/b:+.2f}" for a,b in r)+f"   mean {r[:,0].mean()/r[:,1].mean():+.2f}",flush=True)
