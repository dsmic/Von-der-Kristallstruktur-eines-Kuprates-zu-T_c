"""U = 0 check of the twisted Nambu path (uniform-gauge twist theta = 2 pi (sx, sy), gauge-covariant P_d): a Slater state (Delta = 0,
mu0 in the gap of the twisted spectrum) must give E = 2 sum of the lowest Nsp eps(k) and the free P_d(0, r) of the k-space formula
(code/fig_pd_limes.pd_k, Wilson line removed). usage: python test_twist_free.py"""
import sys, os
import numpy as np, jax, jax.numpy as jnp
jax.config.update("jax_enable_x64", True)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import vafqmc_nambu as vn
from vafqmc import hopping, pair_spec
import importlib.util
spec_ = importlib.util.spec_from_file_location("fpl", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "code", "fig_pd_limes.py"))
fpl = importlib.util.module_from_spec(spec_); spec_.loader.exec_module(fpl)

for (L, Nsp, tp, tpp, sx, sy) in ((8, 26, -0.2, 0.0, 0.31, -0.17), (10, 42, -0.19, 0.18, -0.43, 0.12), (12, 58, 0.0, 0.0, 0.5 - 1e-9, 0.0)):
    sx = -0.5 if abs(sx - 0.5) < 1e-6 else sx
    Ax, Ay = 2 * np.pi * sx / L, 2 * np.pi * sy / L
    h = hopping(L, L, tp, tpp, A=Ax, Ay=Ay)
    e = np.linalg.eigvalsh(h); mu0 = 0.5 * (e[Nsp - 1] + e[Nsp]); gap = e[Nsp] - e[Nsp - 1]
    th, build = vn.nambu_builder(L, L, 2 * Nsp, 0.0, 2, 0.5, tp, tpp, False, Ax, mu0=mu0, d0=0.0, af0=0.0, Ay=Ay, wind=(0, 0))
    p = build(th)
    eloc, nloc, jloc, logdens, egc = vn.make_funcs(jnp.asarray(h), 0.0)
    x = jnp.asarray(np.where(np.random.default_rng(1).random((2, 2, L * L)) < 0.5, 1.0, -1.0))
    E, ph, lw = eloc(p, x); Nl = nloc(p, x)[0]
    disps = [(0, r) for r in range(2, L // 2 + 1)] + [(r, 0) for r in range(2, L // 2 + 1)] + [(2, 2)]
    sp_ = pair_spec(L, L, disps, False, False, (0, 0))
    Pd = np.asarray(egc.pair(p, x, sp_)[0])
    ref = fpl.pd_k(L, Nsp, tp, tpp, (sx, sy), disps)
    print(f"{L}x{L} Nsp {Nsp} tw ({sx:+.2f},{sy:+.2f}) gap {gap:.3f}: E {complex(E).real:.10f} vs 2 sum eps {2 * e[:Nsp].sum():.10f}, N {complex(Nl).real:.6f}")
    print("   max |P_d - free| %.2e  max |Im P_d| %.2e  (sample: P(0,%d) %.6f vs %.6f)" % (max(abs(Pd[i].real - ref[d]) for i, d in enumerate(disps)),
          np.abs(Pd.imag).max(), L // 2, Pd[L // 2 - 2].real, ref[(0, L // 2)]))
