"""Hopping parameters of a one-band Wannier Hamiltonian (seedname_hr.dat).
Convention: H = -sum t_R c^+ c, i.e. t = -H(1,0,0), t' = -H(1,1,0), t'' = -H(2,0,0), t_z = -H(0,0,1).
Usage: python hr_params.py w1/hg1201_hr.dat [label]   (appends a line to hr_params.jsonl)"""
import json
import sys

import numpy as np


def read_hr(path):
    with open(path) as f:
        f.readline()
        nw = int(f.readline()); nr = int(f.readline())
        deg = []
        while len(deg) < nr:
            deg += [int(x) for x in f.readline().split()]
        H = {}
        for line in f:
            p = line.split()
            R = tuple(int(x) for x in p[:3]); m, n = int(p[3]), int(p[4])
            H.setdefault(R, np.zeros((nw, nw), complex))[m - 1, n - 1] = (float(p[5]) + 1j * float(p[6]))
    return nw, H, dict(zip(sorted(H), deg))


if __name__ == "__main__":
    nw, H, _ = read_hr(sys.argv[1])
    assert nw == 1, "one-band only"
    h = {R: H[R][0, 0].real for R in H}
    r = dict(label=sys.argv[2] if len(sys.argv) > 2 else sys.argv[1], eps0=h[(0, 0, 0)],
             t=-h[(1, 0, 0)], tp=-h[(1, 1, 0)], tpp=-h[(2, 0, 0)], t3=-h.get((2, 1, 0), 0.0), tz=-h.get((0, 0, 1), 0.0),
             imag_max=float(max(abs(H[R][0, 0].imag) for R in H)))
    r["tp/t"] = r["tp"] / r["t"]; r["tpp/t"] = r["tpp"] / r["t"]
    print("  ".join(f"{k}={v:.4f}" if isinstance(v, float) else f"{k}={v}" for k, v in r.items()))
    with open("hr_params.jsonl", "a") as f:
        f.write(json.dumps(r) + "\n")
