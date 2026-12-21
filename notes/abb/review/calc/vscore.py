# varbench V-score: N_e * Var / (E - E_inf)^2, E_inf = U Nup Ndn / Ns  (Wu et al., Science 2024)
rows=[("4x4 7+7 SBP p44n7_hg",16,7,7,-14.4054,0.174),("4x4 7+7 Slater s44n7_hg",16,7,7,-14.3994,0.554),
("6x3 8+8 SBP p63_hg",18,8,8,-12.0517,0.954),("6x3 8+8 Slater s63_hg",18,8,8,-12.0340,1.241),
("12x6 Hg th126_A0c_cy2",72,31,31,-58.4231,4.62),("12x6 t'=0 fq126_A0c",72,31,31,-56.1659,3.28),
("16x8 Hg fh168_A0",128,54,54,-107.4326,7.88),("10x10 joint j1010",100,44,44,-77.4371,8.09),
("10x10 SBP g1010_A0 (400it)",100,44,44,-77.1480,10.38),("10x10 Slater s1010 (300it)",100,44,44,-76.7229,8.97),
("12x12 SBP g1212_A0b",144,64,64,-109.1694,10.05),("10x15 t1015",150,66,66,-115.9092,12.28),
("9x9 joint j33_99",81,36,36,-61.0165,10.59)]
U=8.0
print(f"{'state':30s} {'E/site':>8s} {'var/site':>8s} {'V(proj: N var/E^2)':>18s} {'V varbench':>10s}")
for name,Ns,nu,nd,E,var in rows:
    Einf=U*nu*nd/Ns; V=(nu+nd)*var/(E-Einf)**2; Vp=Ns*var/E**2
    print(f"{name:30s} {E/Ns:8.4f} {var/Ns:8.4f} {Vp:18.3f} {V:10.4f}")
# literature: Rende 12x12 t'=-0.2 n=0.875 E/site -0.74425 var/site 0.035 ; Viteritti 8x8 ; Chen NN-GPEPS 16x16 t'=0 var/site 0.013 E -0.7601
for name,n,e,v in [("Rende SBP 12x12 t'=-0.2",0.875,-0.74425,0.035),("Rende SBP 24x24",0.875,-0.74397,0.054),("Viteritti Pfaff T+R 8x8",0.875,-0.75058,0.016),("Viteritti Det (no proj) 8x8",0.875,-0.74512,0.037),("Chen NN-GPEPS 16x16 t'=0",0.875,-0.760115,0.013)]:
    einf=U*(n/2)**2; print(f"{name:30s} {e:8.4f} {v:8.4f} {'':18s} {n*v/(e-einf)**2:10.4f}")
# empirical energy-variance slope from Viteritti 8x8 Table I (E0=-0.7540)
import numpy as np
d=np.array([(0.037,-0.74512),(0.024,-0.74834),(0.019,-0.74993),(0.037,-0.74649),(0.022,-0.74934),(0.017,-0.75026),(0.037,-0.74705),(0.021,-0.74952),(0.016,-0.75058)])
A=np.vstack([d[:,0],np.ones(len(d))]).T; s,c=np.linalg.lstsq(A,d[:,1],rcond=None)[0]
print("Viteritti 8x8: E = %.4f + %.3f * var/site"%(c,s), " -> error at var/site 0.070: %.4f"%(s*0.070), " at 0.035: %.4f"%(s*0.035))
# pairing conversions: project P_d = 4 Delta_b^2 ; Cp(Rende/Chen/Xu) = Delta_b^2 ; Schmid F_SC = 4 Delta_b
for lab,Pd in [("12x12/10x15 plateau",0.0055),("10x10",0.0088),("16x8 lo",0.003),("16x8 hi",0.0045),("10x5",0.0020)]:
    print(f"{lab:22s} P_d={Pd:.4f} -> |<D>|={np.sqrt(Pd):.3f}  Delta_b={np.sqrt(Pd)/2:.4f}  Cp-equiv={Pd/4:.5f}")
for lab,db in [("Xu CP-AFQMC 1/8",0.017),("Xu 1/5",0.016),("Rende SBP TDL",0.022),("Schmid mVMC Hg (F=0.09)",0.09/4),("Chen BCS-bf t'=0 TDL",0.0383),("Chen BCS-bf t'=-0.2 TDL",0.019)]:
    print(f"{lab:26s} Delta_b={db:.4f} -> P_d(project conv)={4*db**2:.5f}")
# Schmid empirical Tc ~ 0.16 |t1| F_SC applied to project numbers
kB=8.617e-5
for t,F,lab in [(0.544,0.09,"Schmid Hg"),(0.461,4*0.037,"project 12x12 plateau"),(0.461,4*0.022,"project if TDL like Rende")]:
    print(f"{lab:28s} Tc = {0.16*t*F/kB:.0f} K")
