# 4x4, 7+7: core 5 k-points filled per spin; 2 up + 2 dn in 6-fold shell (eps=0).
# 1st-order degenerate PT: H = U/N sum c+_{k+q up} c_{k up} c+_{p-q dn} c_{p dn} restricted to shell.
import numpy as np, itertools as it
from scipy.optimize import minimize
L=4; N=16
sh=[(1,1),(3,3),(1,3),(3,1),(2,0),(0,2)]   # a1,a2,b1,b2,C,D in units 2pi/4
idx={k:i for i,k in enumerate(sh)}
add=lambda k,q:((k[0]+q[0])%L,(k[1]+q[1])%L)
neg=lambda k:((-k[0])%L,(-k[1])%L)
basis=[(u,d) for u in it.combinations(range(6),2) for d in it.combinations(range(6),2)
       if add(add(sh[u[0]],sh[u[1]]),add(sh[d[0]],sh[d[1]]))==(0,0)]
bi={b:i for i,b in enumerate(basis)}
def hop(occ,i,j):  # c+_i c_j on sorted tuple, returns (sign,newocc) or None
    if j not in occ: return None
    o=list(occ); s=(-1)**o.index(j); o.remove(j)
    if i in o: return None
    s*= (-1)**sum(1 for x in o if x<i); o.append(i); return s,tuple(sorted(o))
H=np.zeros((len(basis),)*2)
for (u,d),n in bi.items():
    for k in u:
      for p in d:
        for kq in range(6):
            q=( (sh[kq][0]-sh[k][0])%L,(sh[kq][1]-sh[k][1])%L)
            pq=add(sh[p],neg(q))
            if pq not in idx: continue
            r1=hop(u,kq,k); r2=hop(d,idx[pq],p)
            if r1 and r2: H[bi[(r1[1],r2[1])],n]+=r1[0]*r2[0]/N
w,v=np.linalg.eigh(H); print("dim",len(basis),"eig (x U):",np.round(w,4))
# symmetry ops on k: C4 (kx,ky)->(-ky,kx), Mx (kx,ky)->(-kx,ky)
def op(f):
    P=np.zeros_like(H)
    for (u,d),n in bi.items():
        def m(occ):
            im=[idx[f(sh[x])] for x in occ]; s=1
            for a in range(len(im)):
                for b in range(a+1,len(im)):
                    if im[a]>im[b]: s=-s
            return s,tuple(sorted(im))
        su,uu=m(u); sd,dd=m(d); P[bi[(uu,dd)],n]=su*sd
    return P
C4=op(lambda k:((-k[1])%L,k[0])); Mx=op(lambda k:((-k[0])%L,k[1]))
paired=np.array([ [sh[x] for x in u]==[None]*0 or sorted(idx[neg(sh[x])] for x in u)==list(d) for (u,d) in basis])
for i in range(4):
    x=v[:,i]; print(f"E={w[i]:+.4f}U  C4={x@C4@x:+.2f} Mx={x@Mx@x:+.2f}  Gewicht gepaart={np.sum(x[paired]**2):.3f}")
# best AGP: (sum g_k b_k)^2, b_k=c+_{k up} c+_{-k dn}
def agp(g):
    y=np.zeros(len(basis))
    for k,kp in it.permutations(range(6),2):
        u=(k,kp); d=(idx[neg(sh[k])],idx[neg(sh[kp])])
        # b_k b_k' = - c+k up c+k' up c+-k dn c+-k' dn
        s=-1*(1 if u[0]<u[1] else -1)*(1 if d[0]<d[1] else -1)
        y[bi[(tuple(sorted(u)),tuple(sorted(d)))]]+=s*g[k]*g[kp]
    return y
for i in range(2):
    x=v[:,i]; best=0
    for t in range(200):
        r=minimize(lambda g:-(agp(g)@x)**2/max(agp(g)@agp(g),1e-12),np.random.randn(6))
        best=max(best,-r.fun)
    print(f"Zustand {i}: beste AGP-Fidelity = {best:.3f}")
print("---- 7-dim Nullraum (1. Ordnung) nach Symmetrie zerlegen")
Md=op(lambda k:(k[1],k[0]))
Z=v[:,np.abs(w)<1e-9]
# simultaneous diag: C4+Mx-combination, random linear comb of commuting ops is not commuting (C4,Mx don't commute) -> use class projectors
G=[np.eye(len(H))]; 
for _ in range(10):
    G=list({tuple(np.round(g,6).ravel()):g for g in G+[g@C4 for g in G]+[g@Mx for g in G]}.values())
print("Gruppenordnung",len(G))
def chi(g):
    # identify element by action: return characters of B1: C4-type -> -1, Mx-type +1, Md-type -1
    pass
# projector onto B1 via character from rep: build group as words
els={}; frontier=[("",np.eye(len(H)))]
while frontier:
    w_,g=frontier.pop(); key=tuple(np.round(g,6).ravel())
    if key in els: continue
    els[key]=(w_,g); frontier+= [(w_+"r",g@C4),(w_+"m",g@Mx)]
def charB1(word):  # B1: r->-1, m->+1
    return (-1)**word.count("r")
def charB2(word): return (-1)**word.count("r")*(-1)**word.count("m")
def charA1(word): return 1
def charA2(word): return (-1)**word.count("m")
for nm,ch in [("A1",charA1),("A2",charA2),("B1",charB1),("B2",charB2)]:
    P=sum(ch(wd)*g for wd,g in els.values())/len(els)
    S=Z.T@P@Z; ev,ew=np.linalg.eigh(S); sel=ew[:,ev>0.5]
    print(nm,"Dimension im Nullraum:",sel.shape[1])
    for j in range(sel.shape[1]):
        x=Z@sel[:,j]; x/=np.linalg.norm(x); best=0
        for t in range(100):
            r=minimize(lambda g:-(agp(g)@x)**2/max(agp(g)@agp(g),1e-12),np.random.randn(6)); best=max(best,-r.fun)
        print(f"   Zustand: Gewicht gepaart={np.sum(x[paired]**2):.3f}  beste AGP-Fidelity={best:.3f}  Md={x@Md@x:+.2f}")
print("---- Maximum über den ganzen Unterraum")
Dp=np.diag(paired.astype(float))
for nm,ch in [("A1",charA1),("B1",charB1),("B2",charB2),("alle 7",None)]:
    if ch: 
        P=sum(ch(wd)*g for wd,g in els.values())/len(els); S=Z.T@P@Z; ev,ew=np.linalg.eigh(S); B=Z@ew[:,ev>0.5]
    else: B=Z
    pw=np.linalg.eigvalsh(B.T@Dp@B).max(); best=0
    for t in range(300):
        r=minimize(lambda g:-np.sum((B.T@agp(g))**2)/max(agp(g)@agp(g),1e-12),np.random.randn(6)); best=max(best,-r.fun)
    print(f"{nm}: max Gewicht gepaart={pw:.3f}  max AGP-Fidelity={best:.3f}")
