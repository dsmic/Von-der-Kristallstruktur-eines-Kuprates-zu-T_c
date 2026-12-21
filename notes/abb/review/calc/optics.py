# convert plasma frequencies (van Heumen et al. PRB 75, 054522 (2007), Hg1201 optimal) to the phase stiffness J = hbar^2 d/(4 mu0 e^2 lambda^2), lambda = c/omega_p
import numpy as np
hbar=1.054571817e-34; mu0=1.25663706e-6; e=1.602176634e-19; kB=1.380649e-23; d=0.951e-9; tK=5350.0
pref=hbar**2/(4*mu0*e**2)
def J_of_lambda(lam): return pref*d/lam**2/kB   # K
hc=197.3269804 # eV nm
for lab,wp_eV in [("omega_ps 9600 cm-1 (superfluid, 10 K)",9600*1.239841984e-4),("Drude omega_p 1.5 eV (300 K fit)",1.5),("extended Drude omega_p 16500 cm-1",16500*1.239841984e-4)]:
    lam=hc/wp_eV*1e-9; J=J_of_lambda(lam); print(f"{lab:40s} lambda={lam*1e9:6.1f} nm  J={J:6.0f} K = {J/tK:.3f} t")
print("lambda 155 nm:",round(J_of_lambda(155e-9)),"K =",round(J_of_lambda(155e-9)/tK,4),"t")
