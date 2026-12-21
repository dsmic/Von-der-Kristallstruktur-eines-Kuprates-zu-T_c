"""Hidden positivity test (Lieb 1989, spin-space reflection positivity).

Write the ground state as a matrix over up and down configurations,
    |psi> = sum_{a,b} W[a,b] c+_{a,up} c+_{b,dn} |0>     (all up operators left of all down operators),
which is exactly the array V[a,b] of code/sign_fock.py. For U <= 0 and N_up = N_dn, Lieb's theorem says
W can be chosen symmetric and positive semidefinite, although its entries have both signs (Fock-basis
sign problem). This is the ground-state version of the DQMC weight (det)^2 >= 0: every HS field gives
phi_s (x) phi_s with weight w_s >= 0, so W = sum_s w_s phi_s phi_s^T.

Diagnostics per case: fraction of negative entries of W (Fock-basis signs) and the negative spectral
weight  sum|lambda_<0| / sum|lambda|  of W (0 for positive semidefinite).
Usage: python code/lieb_W.py   -> data/lieb_W.jsonl
"""
import json
import os
import sys

import numpy as np
from scipy.sparse.linalg import eigsh

sys.path.insert(0, os.path.dirname(__file__))
from sign_fock import Model  # noqa: E402

out = open("data/lieb_W.jsonl", "w")
print(f"{'cluster':7s} {'N':5s} {'U':>5s} {'gap':>8s} {'asym':>8s} {'neg.entries':>11s} "
      f"{'lam_min':>9s} {'lam_max':>8s} {'neg.spec.weight':>15s}")
for (Lx, Ly, N) in ((4, 4, 2), (4, 4, 3), (4, 4, 4)):
    for U in (-8.0, -4.0, -1.0, 1.0, 4.0, 8.0):
        m = Model(Lx, Ly, N, N, U)
        w, v = eigsh(m.op(), k=2, which="SA", tol=1e-11)
        o = np.argsort(w); w, v = w[o], v[:, o]
        W = v[:, 0].reshape(m.shape)
        if np.trace(W) < 0:
            W = -W
        asym = np.abs(W - W.T).max() / np.abs(W).max()
        Ws = (W + W.T) / 2
        lam = np.linalg.eigvalsh(Ws)
        big = np.abs(W) > 1e-8 * np.abs(W).max()
        negfrac = float((W[big] < 0).mean())
        negw = float(np.abs(lam[lam < 0]).sum() / np.abs(lam).sum())
        r = dict(Lx=Lx, Ly=Ly, N=N, U=U, gap=float(w[1] - w[0]), asym=float(asym), neg_entries=negfrac,
                 lam_min=float(lam.min()), lam_max=float(lam.max()), neg_spectral_weight=negw)
        out.write(json.dumps(r) + "\n"); out.flush()
        print(f"{Lx}x{Ly}    {N}+{N}  {U:5.1f} {r['gap']:8.4f} {asym:8.1e} {negfrac:11.3f} "
              f"{lam.min():9.2e} {lam.max():8.2e} {negw:15.2e}", flush=True)
