"""mu0 (middle of the N0/2 gap of the twisted h_MF(alpha0) of a Nambu pkl with Delta0 = 0) for a list of twists.
usage: mu_twists.py pkl Lx Ly N0 < twists.txt (lines 'sx sy ...') -> lines 'sx sy mu gap'"""
import sys, pickle, numpy as np
sys.path.insert(0, ".")
from vafqmc import hopping
p = pickle.load(open(sys.argv[1], "rb")); Lx, Ly, N0 = int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4])
tp0, tpp0, daf0 = [float(x) for x in np.asarray(p["alpha0"])[:3]]
stag = np.array([(-1.0) ** (i % Lx + i // Lx) for i in range(Lx * Ly)])
for line in sys.stdin:
    if not line.strip(): continue
    sx, sy = (float(t) for t in line.split()[:2])
    e = np.linalg.eigvalsh(hopping(Lx, Ly, tp0, tpp0, A=2 * np.pi * sx / Lx, Ay=2 * np.pi * sy / Ly) + np.diag(daf0 * stag))
    print(f"{line.split()[0]} {line.split()[1]} {0.5 * (e[N0 // 2 - 1] + e[N0 // 2]):.6f} {e[N0 // 2] - e[N0 // 2 - 1]:.4f}")
