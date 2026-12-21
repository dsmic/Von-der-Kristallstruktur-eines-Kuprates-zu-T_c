"""Warm start for longer projection at fixed dtau: from an optimised L-layer parameter set build L*m layers.
mode 'repeat': layers (T_1..T_{L-1}, a) repeated m times; the half steps T_0, T_L at the ends kept, at each junction
T_L + T_0 (two half steps -> one full step). mode 'phi': only phi from the optimised set, T and a fresh (h dtau, lam0).
usage: python extend_params.py in.pkl out.pkl m mode [Lx Ly U tau_new tp tpp]"""
import sys, pickle, numpy as np
src, dst, m, mode = sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4]
p = pickle.load(open(src, "rb"))
T, a = np.asarray(p["T"]), np.asarray(p["a"])   # (L+1, 2, N, N), (L, N)
L = a.shape[0]
if mode == "repeat":
    mid = [T[l] for l in range(1, L)]
    Tn = [T[0]] + mid
    for r in range(1, m):
        Tn += [T[L] + T[0]] + mid
    Tn += [T[L]]
    q = dict(p); q["T"] = np.stack(Tn); q["a"] = np.concatenate([a] * m)
    if "Ti" in p:
        Ti = np.asarray(p["Ti"]); midi = [Ti[l] for l in range(1, L)]; Tin = [Ti[0]] + midi
        for r in range(1, m): Tin += [Ti[L] + Ti[0]] + midi
        q["Ti"] = np.stack(Tin + [Ti[L]])
elif mode == "phi":
    sys.path.insert(0, "."); from vafqmc import hopping
    Lx, Ly, U, tau, tp, tpp = int(sys.argv[5]), int(sys.argv[6]), float(sys.argv[7]), float(sys.argv[8]), float(sys.argv[9]), float(sys.argv[10])
    h = hopping(Lx, Ly, tp, tpp); Ln = L * m; dt = tau / Ln; N = h.shape[0]
    q = dict(p); q["T"] = np.stack([np.stack([h * dt * (0.5 if l in (0, Ln) else 1.0)] * 2) for l in range(Ln + 1)])
    q["a"] = np.full((Ln, N), np.arccosh(np.exp(dt * U / 2)))
print(f"{src}: L {L} -> {q['a'].shape[0]} ({mode})")
pickle.dump(q, open(dst, "wb"))
