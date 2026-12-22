"""Example of notes/tutorial_dqmc.md: DQMC (code/tut_dqmc_runs.sh, 4x2, U -4, mu -0.5) at dtau 0.1 / 0.05, extrapolation (4 X_0.05 - X_0.1)/3, against ED
(code/ref/ed_4x2.jsonl, code/ed_ahm.py). Without own runs in data/tut_dqmc it shows our stored results (code/ref/dqmc_4x2.json).
Usage (from the project root): python code/tut_dqmc_compare.py"""
import sys,json,glob,re; sys.path.insert(0,"code"); from smoqy_read import observables
ed={(r["beta"]):r for r in map(json.loads,open("code/ref/ed_4x2.jsonl")) if r["U"]==-4}
R={}
for f in sorted(glob.glob("data/tut_dqmc/ahm_*")):
    b,dt=[float(v) for v in re.search(r"_b([\d.]+)_dt([\d.]+)-",f).groups()]; R[b,dt]=observables(f)
if len(R)<4: print("no own runs in data/tut_dqmc: stored results from code/ref/dqmc_4x2.json"); R={tuple(map(float,k.split())):v for k,v in json.load(open("code/ref/dqmc_4x2.json")).items()}
for b in (2.,4.):
    print("beta",b,"sign",R[b,.05]["sgn"][0])
    for k in ("n","docc","kin_x","Ps","LamL","LamT"):
        x,y=R[b,.1][k],R[b,.05][k]; e=(4*y[0]-x[0])/3; de=((4*y[1])**2+x[1]**2)**.5/3
        print(f"  {k:6s} dt.1 {x[0]:.4f}({x[1]:.4f})  dt.05 {y[0]:.4f}({y[1]:.4f})  extrap {e:.4f}({de:.4f})  ED {ed[b][k]:.4f}  dev {abs(e-ed[b][k])/de:.1f}s")
