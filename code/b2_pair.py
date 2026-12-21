"""Singlet pair-pair correlations (and optionally the 1-pdm) of a block2 MPS on an Lx x Ly cylinder (idx = x*Ly + y).
Delta+_ij = (c+_iu c+_jd - c+_id c+_ju)/sqrt2.  Reference: y bond (x0,0)-(x0,1).  For r = 1..rmax measures
<Delta+_ref Delta_tgt> summed over the Ly targets in column x0+r with weight 1 (uniform, "_u") and (-1)^y ("_s"):
  Y: y bonds (x0+r,y)-(x0+r,y+1),  X: x bonds (x0+r,y)-(x0+r+1,y).
d-wave on a cylinder: Y_u/Ly ~ P_yy, X_u/Ly ~ P_yx (opposite sign); plaquette-type pattern shows up in the _s sums.
Usage: python code/b2_pair.py Lx Ly N U out.txt [--scratch dir (load KET)] [--solve m (test: own DMRG)] [--sz] [--x0 2] [--rmax 8] [--pdm1]
"""
import argparse
import time

import numpy as np
from pyblock2.driver.core import DMRGDriver, SymmetryTypes

p = argparse.ArgumentParser()
p.add_argument("Lx", type=int); p.add_argument("Ly", type=int); p.add_argument("N", type=int); p.add_argument("U", type=float)
p.add_argument("out"); p.add_argument("--scratch", default=None); p.add_argument("--solve", type=int, default=0)
p.add_argument("--sz", action="store_true"); p.add_argument("--x0", type=int, default=2); p.add_argument("--rmax", type=int, default=8)
p.add_argument("--threads", type=int, default=12); p.add_argument("--mem", type=float, default=20.0); p.add_argument("--pdm1", action="store_true")
a = p.parse_args()
Lx, Ly = a.Lx, a.Ly; L = Lx * Ly
idx = lambda x, y: x * Ly + (y % Ly)
drv = DMRGDriver(scratch=a.scratch or "/tmp/b2pair_test", symm_type=SymmetryTypes.SZ if a.sz else SymmetryTypes.SU2,
                 n_threads=a.threads, stack_mem=int(a.mem * 1024**3))
drv.initialize_system(n_sites=L, n_elec=a.N, spin=0)
out = open(a.out, "w"); t0 = time.time()

if a.solve:   # small test system: own ground state (same H as code/dmrg_b2.py, t' = t'' = 0)
    b = drv.expr_builder()
    for x in range(Lx):
        for y in range(Ly):
            for dx, dy in ((1, 0), (0, 1)):
                if x + dx > Lx - 1 or (dx == 0 and Ly <= 1) or (dx == 0 and Ly == 2 and y == 1):
                    continue
                i, j = idx(x, y), idx(x + dx, y + dy)
                if a.sz:
                    b.add_term("cd", [i, j, j, i], [-1.0, -1.0]); b.add_term("CD", [i, j, j, i], [-1.0, -1.0])
                else:
                    b.add_term("(C+D)0", [i, j, j, i], [-np.sqrt(2)] * 2)
    if a.sz:
        b.add_term("cdCD", np.array([[i] * 4 for i in range(L)]).flatten(), [a.U] * L)
    else:
        b.add_term("((C+(C+D)0)1+D)0", np.array([[i] * 4 for i in range(L)]).flatten(), [a.U] * L)
    mpo = drv.get_mpo(b.finalize(), iprint=0)
    ket = drv.get_random_mps(tag="KET", bond_dim=a.solve, nroots=1, occs=[a.N / L] * L)
    E = drv.dmrg(mpo, ket, n_sweeps=16, bond_dims=[a.solve] * 16, noises=[1e-4] * 4 + [1e-5] * 4 + [0] * 8,
                 thrds=[1e-10] * 16, iprint=0, tol=1e-10)
    print(f"# test ground state E = {E:.10f}", file=out, flush=True)
else:
    ket = drv.load_mps("KET")
norm = drv.expectation(ket, drv.get_identity_mpo(), ket)
print(f"# {'SZ' if a.sz else 'SU2'} {Lx}x{Ly} N={a.N} x0={a.x0} norm={norm:.8f}  bond dim {ket.info.bond_dim}", file=out, flush=True)


def add_pp(b, i, j, k, l, w):   # w * Delta+_ij Delta_kl
    if a.sz:   # Delta+_ij = (c_i C_j - C_i c_j)/sqrt2, Delta_kl = (D_l d_k - d_l D_k)/sqrt2  (c/C: up/dn creation, d/D annihilation)
        for op, s in (("cCDd", 1), ("cCdD", -1), ("CcDd", -1), ("CcdD", 1)):
            b.add_term(op, [i, j, l, k], 0.5 * s * w)
    else:
        b.add_term("((C+C)0+(D+D)0)0", [i, j, k, l], -w)   # sign fixed against the explicit SZ form (test 4x3)


def meas(terms):   # terms: list of (i, j, k, l, w)
    b = drv.expr_builder()
    for t in terms:
        add_pp(b, *t)
    m = drv.get_mpo(b.finalize(adjust_order=True), iprint=0)
    return drv.expectation(ket, m, ket) / norm


i0, j0 = idx(a.x0, 0), idx(a.x0, 1)
print(f"# self <Delta+_ref Delta_ref> = {meas([(i0, j0, i0, j0, 1.0)]):+.6e}  (must be > 0)", file=out, flush=True)
print("# r  Y_u  Y_s  X_u  X_s   (sums over the Ly targets of column x0+r; reference y bond (x0,0)-(x0,1))", file=out, flush=True)
for r in range(1, a.rmax + 1):
    x = a.x0 + r
    if x > Lx - 1:
        break
    row = []
    for kind in ("Y", "X"):
        if kind == "X" and x + 1 > Lx - 1:
            row += [float("nan")] * 2; continue
        tg = [(idx(x, y), idx(x, y + 1)) if kind == "Y" else (idx(x, y), idx(x + 1, y)) for y in range(Ly)]
        for stag in (False, True):
            row.append(meas([(i0, j0, k, l, (-1.0) ** y if stag else 1.0) for y, (k, l) in enumerate(tg)]))
    print(f"{r} " + " ".join(f"{v:+.6e}" for v in row) + f"   ({time.time() - t0:.0f}s)", file=out, flush=True)
if a.pdm1:
    dm = drv.get_1pdm(ket)
    dm = dm if dm.ndim == 2 else dm.sum(0)   # SZ: (2, L, L) -> spin sum
    n = np.diag(dm).real
    print("# density n(x,y), rows x:", file=out)
    for x in range(Lx):
        print(" ".join(f"{n[idx(x, y)]:.5f}" for y in range(Ly)), file=out)
    print("# G(r) = sum_s <c+_(x0,0) c_(x0+r,0)>:", file=out)
    print(" ".join(f"{dm[idx(a.x0, 0), idx(a.x0 + r, 0)].real:+.6e}" for r in range(0, Lx - a.x0)), file=out, flush=True)
print(f"# done ({time.time() - t0:.0f}s)", file=out, flush=True)
