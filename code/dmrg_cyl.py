"""DMRG (TeNPy) for the t-t'-t'' Hubbard model on a width-Ly cylinder (open along x, periodic around y), or a torus.
H = -sum t_ij c+_i c_j + U sum n_up n_dn,  t: (1,0),(0,1); t': (1,1),(1,-1); t''_x: (2,0); t''_y: (0,2).
Note: on Ly=4 periodic, a (0,2) bond connects the same pair twice (TeNPy adds it from both ends) -> effective 2 t''_y,
the same folding as in nqs_sbp.py with PBC; --tppy lets t''_y differ from t''_x (e.g. 0 or t''/2).
Measures: energy per sweep, density and S_z profiles, and the singlet pair correlations
  P_ab(r) = <Delta+_a(x0) Delta_b(x0+r)>, Delta+_a(x) = (c+_{i up} c+_{j dn} - c+_{i dn} c+_{j up})/sqrt2 on bond a (y: vertical
  bond (x,y)-(x,y+1), x: horizontal (x,y)-(x+1,y)), y0 = 0, x0 = Lx/4 (away from the open edge), r = 1..Lx/2.
Usage: python code/dmrg_cyl.py Lx Ly Nup Ndn U tag [--tp] [--tpp] [--tppy] [--torus] [--chi 500,1000,2000] [--sweeps 4]
"""
import argparse
import json
import time

import numpy as np
from tenpy.algorithms import dmrg
from tenpy.models.lattice import Square
from tenpy.models.model import CouplingMPOModel
from tenpy.networks.mps import MPS
from tenpy.networks.site import SpinHalfFermionSite

p = argparse.ArgumentParser()
p.add_argument("Lx", type=int); p.add_argument("Ly", type=int); p.add_argument("Nup", type=int); p.add_argument("Ndn", type=int)
p.add_argument("U", type=float); p.add_argument("tag")
p.add_argument("--tp", type=float, default=0.0); p.add_argument("--tpp", type=float, default=0.0)
p.add_argument("--tppy", type=float, default=None, help="t'' along y (default: = --tpp)")
p.add_argument("--torus", action="store_true", help="periodic along x too (validation against ED)")
p.add_argument("--chi", default="250,500,1000,2000"); p.add_argument("--sweeps", type=int, default=4, help="sweeps per chi")
p.add_argument("--svd_min", type=float, default=1e-10)
a = p.parse_args()
tppy = a.tpp if a.tppy is None else a.tppy
t0 = time.time()


class TTHubbard(CouplingMPOModel):
    def init_sites(self, model_params):
        return SpinHalfFermionSite(cons_N="N", cons_Sz="Sz")

    def init_lattice(self, model_params):
        site = self.init_sites(model_params)
        bc = ["periodic" if a.torus else "open", "periodic"]
        return Square(a.Lx, a.Ly, site, bc=bc, bc_MPS="finite", order="default")   # snake-free column order

    def init_terms(self, model_params):
        for (dx, dy), t in [((1, 0), 1.0), ((0, 1), 1.0), ((1, 1), a.tp), ((1, -1), a.tp), ((2, 0), a.tpp), ((0, 2), tppy)]:
            if t == 0:
                continue
            if dx >= self.lat.Ls[0] and not a.torus:
                continue
            for s in ("u", "d"):
                self.add_coupling(-t, 0, f"Cd{s}", 0, f"C{s}", np.array([dx, dy]), plus_hc=True)
        self.add_onsite(a.U, 0, "NuNd")


M = TTHubbard({})
L = M.lat.N_sites
# initial product state: holes spread out evenly, then alternating up/down
nh = L - a.Nup - a.Ndn
assert nh >= 0 and a.Nup + a.Ndn <= L and abs(a.Nup - a.Ndn) <= 1 + nh
holes = set(np.round(np.linspace(0, L - 1, nh)).astype(int)) if nh else set()
init, cu, cd = [], 0, 0
for i in range(L):
    if i in holes:
        init.append("empty")
    elif (cu <= cd and cu < a.Nup) or cd >= a.Ndn:
        init.append("up"); cu += 1
    else:
        init.append("down"); cd += 1
assert cu == a.Nup and cd == a.Ndn, (cu, cd, len(holes))
psi = MPS.from_product_state(M.lat.mps_sites(), init, bc="finite")

hist = []
chis = [int(c) for c in a.chi.split(",")]
for k, chi in enumerate(chis):
    pars = {"trunc_params": {"chi_max": chi, "svd_min": a.svd_min}, "max_sweeps": a.sweeps, "min_sweeps": a.sweeps,
            "mixer": k < len(chis) - 1, "max_E_err": 1e-10, "combine": True, "max_trunc_err": 1.0}
    eng = dmrg.TwoSiteDMRGEngine(psi, M, pars)   # fresh engine per chi stage (psi carries over, in place)
    E, psi = eng.run()
    terr = float(eng.sweep_stats["max_trunc_err"][-1]) if eng.sweep_stats.get("max_trunc_err") else float("nan")
    hist.append(dict(chi=chi, E=float(E), trunc_err=terr, time=time.time() - t0))
    print(f"chi {chi}: E = {E:.8f}  E/site = {E / L:.6f}  trunc_err {terr:.2e}  ({time.time() - t0:.0f}s)", flush=True)

# observables
n = psi.expectation_value("Ntot"); sz = psi.expectation_value("Sz")
idx = lambda x, y: M.lat.lat2mps_idx([x % a.Lx, y % a.Ly, 0])


def pair_corr(b1, b2):
    """<Delta+_{b1} Delta_{b2}>, bond = (i, j) as MPS indices; singlet."""
    (i, j), (k, l) = b1, b2
    tot = 0.0
    # Delta+_{ij} = (Cdu_i Cdd_j - Cdd_i Cdu_j)/sqrt2 ; Delta_{kl} = (Cd_l Cu_k - Cu_l Cd_k)/sqrt2
    for (s1, o1, o2), (s2, o3, o4) in [((1, ("Cdu", i), ("Cdd", j)), (1, ("Cd", l), ("Cu", k))),
                                         ((1, ("Cdu", i), ("Cdd", j)), (-1, ("Cu", l), ("Cd", k))),
                                         ((-1, ("Cdd", i), ("Cdu", j)), (1, ("Cd", l), ("Cu", k))),
                                         ((-1, ("Cdd", i), ("Cdu", j)), (-1, ("Cu", l), ("Cd", k)))]:
        tot += 0.5 * s1 * s2 * psi.expectation_value_term([o1, o2, o3, o4])
    return float(np.real(tot))


x0 = a.Lx // 4
pc = {"yy": [], "xx": [], "yx": []}
for r in range(1, (a.Lx // 2 + 1) if a.torus else min(a.Lx // 2, a.Lx - 2 - x0) + 1):
    by0, by1 = (idx(x0, 0), idx(x0, 1)), (idx(x0 + r, 0), idx(x0 + r, 1))
    bx0, bx1 = (idx(x0, 0), idx(x0 + 1, 0)), (idx(x0 + r, 0), idx(x0 + r + 1, 0))
    pc["yy"].append(pair_corr(by0, by1)); pc["xx"].append(pair_corr(bx0, bx1)); pc["yx"].append(pair_corr(by0, bx1))
    print(f"r={r}: P_yy {pc['yy'][-1]:+.5f}  P_xx {pc['xx'][-1]:+.5f}  P_yx {pc['yx'][-1]:+.5f}", flush=True)
res = dict(Lx=a.Lx, Ly=a.Ly, Nup=a.Nup, Ndn=a.Ndn, U=a.U, tp=a.tp, tpp=a.tpp, tppy=tppy, torus=a.torus, hist=hist,
           n=np.asarray(n).reshape(a.Lx, a.Ly).tolist(), sz=np.asarray(sz).reshape(a.Lx, a.Ly).tolist(), pair=pc, x0=x0,
           chi_bond=[int(c) for c in psi.chi], time=time.time() - t0)
print("density per column:", np.round(np.asarray(n).reshape(a.Lx, a.Ly).mean(1), 4).tolist())
json.dump(res, open(a.tag + ".json", "w"))
