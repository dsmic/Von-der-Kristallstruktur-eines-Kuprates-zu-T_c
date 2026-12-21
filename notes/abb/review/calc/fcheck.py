import numpy as np
from rho0b import rho
tp,tpp=-0.19,0.18
r_pbc=rho(12,6,0,0,31,tp,tpp); r_apx=rho(12,6,np.pi,0,30,tp,tpp)
print("12x6 PBC 31+31: rho0_x=%.4f ; APBC-x 30+30: rho0_x=%.4f ; ratio %.3f"%(r_pbc,r_apx,r_apx/r_pbc))
print("NQS: PBC 0.1461(28) (th126_x0.05), APBC-x 0.1212(26) (tx126_x0.05): ratio %.3f"%(0.1212/0.1461))
print("f values: PBC %.3f  APBC-x %.3f"%(0.1461/r_pbc,0.1212/r_apx))
for n in (0.833,0.861): print("TL n=%.3f rho0=%.4f"%(n,rho(600,600,0,0,int(round(n*180000)),tp,tpp)))
