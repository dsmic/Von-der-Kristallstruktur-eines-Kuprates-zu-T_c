"""U=0 reference for code/ed_lanczos_k.py: lowest energy per T_x sector m (same conventions, built from 1-particle ED)."""
import itertools, json, sys, os
import numpy as np
sys.path.insert(0, "code"); from ed_flux import basis, hop_matrices
Lx = Ly = 4; nu = 5; ns = 16
s1 = basis(ns, 1); X, Y = hop_matrices(Lx, Ly, s1)
Tm = np.zeros((ns, ns))
for k, s in enumerate(s1):
    i = int(s).bit_length() - 1; j = (i % Lx + 1) % Lx + Lx * (i // Lx); Tm[list(s1).index(1 << j), k] = 1
out = []
for t in (0, .25, .5, .75, 1, 1.25, 1.5, 1.75):
    A = t * np.pi / 4
    h = (-(np.exp(1j * A) * X + np.exp(-1j * A) * X.T) - (Y + Y.T)).toarray()
    # diagonalize h within T eigenspaces: T eigenvalue exp(i 2 pi q / 4)
    w, V = np.linalg.eig(Tm); lv = []
    for q in range(4):
        P = V[:, np.isclose(w, np.exp(2j * np.pi * q / 4))]; Q, _ = np.linalg.qr(P)
        lv += [(e, q) for e in np.linalg.eigvalsh(Q.conj().T @ h @ Q)]
    best = {}
    for c in itertools.combinations(range(ns), nu):
        e = sum(lv[i][0] for i in c); q = sum(lv[i][1] for i in c) % 4
        best[q] = min(best.get(q, 1e9), e)
    for mu in range(4):
        for md in range(4):
            m = (mu + md) % 4; e = best[mu] + best[md]
            out.append((t, m, e))
res = {}
for t, m, e in out:
    res[(t, m)] = min(res.get((t, m), 1e9), e)
with open("data/ed/flux/U0_k.json", "w") as f:
    json.dump([dict(theta_pi=t, m=m, E0=e) for (t, m), e in sorted(res.items())], f)
for t in (0, .25, .5, .75, 1, 1.25, 1.5, 1.75):
    print(t, " ".join(f"{res[(t, m)]:.4f}" for m in range(4)))
