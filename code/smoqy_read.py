"""Read SmoQyDQMC output folders (CSV from process_measurements) into our conventions.

Verified conventions (stage 0, U=0 vs exact free fermions, 2026-11-19):
  integrated/current momentum, HOPPING_ID (1,1), K_1 = qx index, K_2 = qy index
      == Lambda_xx(q, iw=0) of Paiva et al. 2004 (spin-summed, per site)
  rho_s = (Lambda_xx(1,0) - Lambda_xx(0,1)) / 4,   KT: rho_s = 2T/pi   (transverse q_min estimator)
  rho_s0 = (<-k_x> - Lambda_xx(0,0)) / 4  (uniform twist / helicity modulus on the torus; stage 2
      showed this reproduces Fontenele 2022 / Paiva 2004 values, q_min gives ~10% lower T_c at L<=12)
  equal-time pair, q=0  == <Delta Delta^+>/N  ->  P_s(Paiva) = 2*pair - (1 - n)
  integrated spin_z, q=0 == chi_s with S^z = (n_up - n_dn)/2
  local hopping_energy HOPPING_ID 1 == <k_x> per site (negative), i.e. kin_x = -value
"""
import glob
import os

import numpy as np


def _rows(path):
    with open(path) as f:
        head = f.readline().split()
        rows = [l.split() for l in f if l.strip()]
    return head, rows


def _one(folder, pattern):
    fs = glob.glob(os.path.join(folder, pattern))
    if len(fs) != 1:
        raise FileNotFoundError(f"{pattern} in {folder}: {fs}")
    return fs[0]


def read_global(folder):
    head, rows = _rows(_one(folder, "global_stats*.csv"))
    return {r[0]: (float(r[1]), float(r[3])) for r in rows}


def read_local(folder):
    head, rows = _rows(_one(folder, "local_stats*.csv"))
    return {(r[0], r[1], int(r[2])): (float(r[3]), float(r[5])) for r in rows}


def read_momentum(folder, corr, kind="integrated", id1=1, id2=1):
    """Return dict (kx, ky) -> (mean_real, std)."""
    head, rows = _rows(_one(folder, f"{kind}/{corr}/{corr}_momentum_{kind}_stats*.csv"))
    # header: INDEX X_ID_2 X_ID_1 K_2 K_1 MEAN_REAL MEAN_IMAG STD
    out = {}
    for r in rows:
        if int(r[1]) == id2 and int(r[2]) == id1:
            out[(int(r[4]), int(r[3]))] = (float(r[5]), float(r[7]))
    return out


def observables(folder):
    g = read_global(folder)
    loc = read_local(folder)
    lam = read_momentum(folder, "current", "integrated", 1, 1)
    pair = read_momentum(folder, "pair", "equal-time")
    chi = read_momentum(folder, "spin_z", "integrated")
    n, dn = g["density"]
    o = dict(n=(n, dn), docc=g["double_occ"], sgn=g["sgn"])
    kx, dkx = loc[("hopping_energy", "HOPPING_ID", 1)]
    o["kin_x"] = (-kx, dkx)
    p, dp = pair[(0, 0)]
    o["Ps"] = (2 * p - (1 - n), np.hypot(2 * dp, dn))   # errors treated as independent (rough)
    o["chi_s"] = chi[(0, 0)]
    o["LamL"] = lam[(1, 0)]
    o["LamT"] = lam[(0, 1)]
    # rho_s error: L and T from the same bins are correlated; independent-error estimate is conservative
    o["rho_s"] = ((lam[(1, 0)][0] - lam[(0, 1)][0]) / 4, np.hypot(lam[(1, 0)][1], lam[(0, 1)][1]) / 4)
    o["Lam0"] = lam[(0, 0)]
    o["rho_s0"] = ((-kx - lam[(0, 0)][0]) / 4, np.hypot(dkx, lam[(0, 0)][1]) / 4)
    # y direction (hopping id 2, current pair (2,2)); needed for Lx != Ly
    try:
        lamy = read_momentum(folder, "current", "integrated", 2, 2)
        ky, dky = loc[("hopping_energy", "HOPPING_ID", 2)]
        o["kin_y"] = (-ky, dky)
        o["rho_s0_y"] = ((-ky - lamy[(0, 0)][0]) / 4, np.hypot(dky, lamy[(0, 0)][1]) / 4)
    except (KeyError, StopIteration, IndexError):
        pass
    return o


def stability(folder, logfile=None, dG_max=1e-6):
    """Numerical-stability check of one run.

    dG in the metadata is SmoQy's running maximum of the Green's-function error (wrap vs. recompute)
    over the whole run (reset only if n_stab is adapted). Returns dict with dG, n_stab_init/final,
    number of 'Numerical instability' warnings in the log, and ok = (dG <= dG_max and n_warn == 0
    or only harmless excursions < 10*dG_max).
    """
    import tomllib
    with open(_one(folder, "simulation_info*.toml"), "rb") as f:
        info = tomllib.load(f)
    md = info.get("metadata", info)
    out = dict(dG=float(md.get("dG", float("nan"))), n_stab_init=md.get("n_stab_init"),
               n_stab_final=md.get("n_stab_final"), n_warn=0, dG_log=0.0)
    if logfile and os.path.exists(logfile):
        txt = open(logfile).read()
        out["n_warn"] = txt.count("Numerical instability")
        vals = [float(l.split("=")[1]) for l in txt.splitlines() if l.strip("│ ").startswith("δG =")]
        out["dG_log"] = max(vals, default=0.0)
    worst = max(out["dG"], out["dG_log"])
    out["flag"] = "ok" if worst <= dG_max else ("minor" if worst < 10 * dG_max else "BAD")
    return out
