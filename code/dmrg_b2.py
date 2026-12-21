"""t-t'-t'' Hubbard on an Lx x Ly cylinder (open along x, periodic/antiperiodic around y), block2 DMRG with SU(2) (default) or
U(1)xU(1) (--sz) symmetry. Site order idx(x, y) = x*Ly + y (same as code/dmrg_cyl.jl). H = -sum t_ij c+_i c_j + U sum n_up n_dn.
Usage: python code/dmrg_b2.py Lx Ly N U tag [--tp] [--tpp] [--apbc] [--sz] [--bonds 250,500,...] [--sweeps 4] [--threads 8]
"""
import argparse
import time

import numpy as np
from pyblock2.driver.core import DMRGDriver, SymmetryTypes

p = argparse.ArgumentParser()
p.add_argument("Lx", type=int); p.add_argument("Ly", type=int); p.add_argument("N", type=int); p.add_argument("U", type=float)
p.add_argument("tag"); p.add_argument("--tp", type=float, default=0.0); p.add_argument("--tpp", type=float, default=0.0)
p.add_argument("--apbc", action="store_true"); p.add_argument("--sz", action="store_true")
p.add_argument("--bonds", default="250,500,1000"); p.add_argument("--sweeps", type=int, default=4)
p.add_argument("--threads", type=int, default=8); p.add_argument("--mem", type=float, default=20.0, help="GB stack memory")
p.add_argument("--scratch", default=None)
p.add_argument("--tol", type=float, default=1e-4, help="stage converged when |dE| per sweep < tol (after the noise sweeps)")
p.add_argument("--maxsweeps", type=int, default=20)
p.add_argument("--dav", type=float, default=1e-10, help="Davidson threshold (noise sweeps); last noiseless sweeps use min(dav, 1e-8)")
p.add_argument("--iprint", type=int, default=1)
p.add_argument("--davmax", type=int, default=4000, help="max Davidson iterations per site (ITensors default does ~3 Krylov steps)")
a = p.parse_args()
Lx, Ly = a.Lx, a.Ly; L = Lx * Ly
idx = lambda x, y: x * Ly + (y % Ly)

hops = []   # (i, j, t_ij) for H = -t_ij (c+_i c_j + c+_j c_i)
for x in range(Lx):
    for y in range(Ly):
        for dx, dy, t in ((1, 0, 1.0), (0, 1, 1.0), (1, 1, a.tp), (1, -1, a.tp), (2, 0, a.tpp), (0, 2, a.tpp)):
            if t == 0 or x + dx > Lx - 1 or (dx == 0 and Ly <= abs(dy)) or (dx == 0 and dy == 1 and Ly == 2 and y == 1):
                continue
            s = -1.0 if (a.apbc and not 0 <= y + dy < Ly) else 1.0
            hops.append((idx(x, y), idx(x + dx, y + dy), t * s))

symm = SymmetryTypes.SZ if a.sz else SymmetryTypes.SU2
drv = DMRGDriver(scratch=a.scratch or f"/tmp/b2_{a.tag}", symm_type=symm, n_threads=a.threads, stack_mem=int(a.mem * 1024**3))
drv.initialize_system(n_sites=L, n_elec=a.N, spin=0)
b = drv.expr_builder()
if a.sz:
    for i, j, t in hops:
        b.add_term("cd", [i, j, j, i], [-t, -t]); b.add_term("CD", [i, j, j, i], [-t, -t])
    b.add_term("cdCD", np.array([[i] * 4 for i in range(L)]).flatten(), [a.U] * L)
else:
    for i, j, t in hops:
        b.add_term("(C+D)0", [i, j, j, i], [-np.sqrt(2) * t] * 2)
    b.add_term("((C+(C+D)0)1+D)0", np.array([[i] * 4 for i in range(L)]).flatten(), [a.U] * L)
mpo = drv.get_mpo(b.finalize(), iprint=0)
bonds = [int(v) for v in a.bonds.split(",")]
ket = drv.get_random_mps(tag="KET", bond_dim=bonds[0], nroots=1, occs=[a.N / L] * L)   # uniform density guess (random start converges very slowly)
t0 = time.time(); out = open(a.tag + ".txt", "w")
print(f"# {'SZ' if a.sz else 'SU2'} {Lx}x{Ly} N={a.N} U={a.U} tp={a.tp} tpp={a.tpp} apbc={a.apbc} nhop={len(hops)}", file=out, flush=True)
for k, m in enumerate(bonds):   # adaptive: noise sweeps, then noiseless sweeps until |dE| < tol or maxsweeps
    nnoise = 8 if k == 0 else 2
    ns = max(a.maxsweeps, nnoise + 2)
    noises = ([1e-4] * 4 + [1e-5] * 4 if k == 0 else [1e-5] * nnoise) + [0.0] * (ns - nnoise)
    E = drv.dmrg(mpo, ket, n_sweeps=ns, bond_dims=[m] * ns, noises=noises, thrds=[a.dav] * nnoise + [min(a.dav, 1e-8)] * (ns - nnoise), iprint=a.iprint, tol=a.tol, dav_max_iter=a.davmax)
    try:
        bd, dws, es = drv.get_dmrg_results(); nsw = len(es); dw = float(np.max(dws[-1])) if len(dws) else float("nan")
    except Exception:
        nsw, dw = -1, float("nan")
    line = f"m {m}: E = {E:.8f}  E/site = {E / L:.6f}  sweeps {nsw}  DW {dw:.3e}  ({time.time() - t0:.0f}s)"
    print(line, flush=True); print(line, file=out, flush=True)
