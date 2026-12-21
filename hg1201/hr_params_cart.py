"""One-band hoppings for an arbitrary primitive cell: match lattice vectors by Cartesian displacement.
t = -H(a,0,0), t' = -H(a,a,0), t'' = -H(2a,0,0), t_z = largest |H| with R_z != 0 (inter-layer).
Usage: python hr_params_cart.py seed_hr.dat cell.npy(Angstrom, rows = a1,a2,a3) a_inplane label"""
import json
import sys

import numpy as np

sys.path.insert(0, __file__.rsplit("/", 1)[0])
from hr_params import read_hr  # noqa: E402

nw, H, _ = read_hr(sys.argv[1]); A = np.load(sys.argv[2]); a = float(sys.argv[3])
assert nw == 1
h = {}
for R, M in H.items():
    rc = np.array(R) @ A
    h[tuple(np.round(rc / a, 3))] = M[0, 0].real


def get(x, y, z=0.0):
    return h[(round(x, 3), round(y, 3), round(z, 3))]


r = dict(label=sys.argv[4], eps0=get(0, 0), t=-get(1, 0), tp=-get(1, 1), tpp=-get(2, 0),
         t_sym_check=max(abs(get(1, 0) - get(0, 1)), abs(get(1, 0) - get(-1, 0))),
         tz_max=max((abs(v) for k, v in h.items() if abs(k[2]) > 1e-6), default=0.0))
r["tp/t"] = r["tp"] / r["t"]; r["tpp/t"] = r["tpp"] / r["t"]
print("  ".join(f"{k}={v:.4f}" if isinstance(v, float) else f"{k}={v}" for k, v in r.items()))
with open("hr_params.jsonl", "a") as f:
    f.write(json.dumps(r) + "\n")
