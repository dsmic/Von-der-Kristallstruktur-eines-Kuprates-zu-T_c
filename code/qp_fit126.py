"""BCS fit of the 12x6 Hg quasiparticle energies (q126h_*, Box): C4 model eps = mu +- sqrt((Z(ef-mu0))^2+(D g/2)^2), plus nematic term eta*g, chi2 profile in D with 0.02 systematic error. Run from the repo root."""
import json, numpy as np
from scipy.optimize import least_squares
E0, dE0 = -58.42313471626434, 0.0043
S = [("rem12",-1.061,1.366,-1),("rem13",-0.930,1.866,-1),("add31",-0.460,-0.5,1),("add22",0.170,1.0,1),
     ("rem21",-1.45,0.0,-1),("rem03",-1.48,2.0,-1),("rem60",-1.48,-2.0,-1),("rem50",-1.466,-1.866,-1),("add41",0.170,-1.0,1),("add23",0.44,1.5,1)]
rows=[]
for t,ef,g,s in S:
    d=json.load(open(f"data/nqs/box/q126h_{t}.json")); E,dE=d["E"],d["dE"]
    eps = (E0-E) if s<0 else (E-E0); err=np.hypot(dE,dE0)
    rows.append((t,ef,g,s,eps,err,d.get("varE"))); print(f"{t:6s} ef {ef:+.3f} g {g:+.3f}  E {E:.4f}({dE*1e4:.0f})  eps {eps:.4f}({err*1e4:.0f})  varE {d.get('varE'):.2f}")
ef=np.array([r[1] for r in rows]); g=np.array([r[2] for r in rows]); s=np.array([r[3] for r in rows]); y=np.array([r[4] for r in rows]); e=np.array([r[5] for r in rows])
def model(p,ef,g,s,gap=True):
    mu,Z,mu0,D=p if gap else (*p,0.0)
    return mu + s*np.sqrt((Z*(ef-mu0))**2 + (D*g/2)**2)
for gap,p0 in ((True,[1.99,0.59,-0.41,0.185]),(False,[1.99,0.59,-0.41])):
    r=least_squares(lambda p:(model(p,ef,g,s,gap)-y)/e,p0)
    J=r.jac; cov=np.linalg.inv(J.T@J); chi2=(r.fun**2).sum(); dof=len(y)-len(p0)
    print("gap" if gap else "nogap", "params", np.round(r.x,4), "+-", np.round(np.sqrt(np.diag(cov)),4), f"chi2/dof {chi2:.1f}/{dof}")
    print("   resid(sigma):", " ".join(f"{t}:{v:+.1f}" for t,v in zip([q[0] for q in rows],r.fun)))
    if gap: cs=np.sqrt(chi2/dof); print("   Delta0 err scaled by sqrt(chi2/dof):", round(np.sqrt(cov[3,3])*max(1,cs),4))
d=dict((r[0],r) for r in rows)
for a,b in (("rem03","rem21"),("rem60","rem21"),("rem50","rem21"),("rem03","rem60"),("add41","add22")):
    print(f"{a}-{b}: {d[a][4]-d[b][4]:+.4f} +- {np.hypot(d[a][5],d[b][5]):.4f}")
print("--- nematic term eta*g in the dispersion")
def m2(p,ef,g,s): mu,Z,mu0,D,eta=p; return mu + s*np.sqrt((Z*(ef-mu0)+eta*g)**2 + (D*g/2)**2)
for D0 in (0.0,0.2,0.4):
    r=least_squares(lambda p:(m2(p,ef,g,s)-y)/e,[1.99,0.55,-0.45,D0,0.03]); cov=np.linalg.inv(r.jac.T@r.jac)
    print("params mu,Z,mu0,D,eta", np.round(r.x,4), "+-", np.round(np.sqrt(np.diag(cov)),4), f"chi2/dof {(r.fun**2).sum():.1f}/5")
    print("   resid:", " ".join(f"{t}:{v:+.1f}" for t,v in zip([q[0] for q in rows],r.fun)))
print("--- profile in D, errors incl. 0.02 systematic")
es=np.hypot(e,0.02)
for D in (0,0.1,0.15,0.2,0.25,0.3,0.4):
    for nem in (False,True):
        f=(lambda p:(m2([*p[:3],D,p[3]],ef,g,s)-y)/es) if nem else (lambda p:(model([*p,D],ef,g,s)-y)/es)
        r=least_squares(f,[1.99,0.55,-0.45,0.03] if nem else [1.99,0.55,-0.45]); print(f"D {D:.2f} {'nem' if nem else 'C4 '} chi2 {(r.fun**2).sum():6.1f}", end="  |  " if not nem else "\n")
