"""Canonical --mf VAFQMC params (alpha t,t',t'',D_AF; alpha0 t'0,t''0,D_AF0; w; c) -> --nambu params (alpha + mu, Delta; alpha0 + mu0, Delta0).
mu0 by bisection so that the start BCS state has <N> = N0 (same hbdg convention as vafqmc_nambu.nambu_builder); Delta0 = 0: mu0 = middle of the
gap of h_MF(alpha0). Optional twist (uniform gauge, pair winding 0): env TWIST="sx,sy".
Usage: can2nambu.py in.pkl out.pkl Lx Ly N0 Delta0 [apbcx]"""
import os
import sys, pickle, numpy as np
sys.path.insert(0, ".")
from vafqmc import hopping
fi, fo, Lx, Ly, N0, d0 = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5]), float(sys.argv[6]); apb = len(sys.argv) > 7
p = pickle.load(open(fi, "rb")); N = Lx * Ly
stp = "sm0" in p                                     # canonical stripe ansatz: alpha (t,t',t''), alpha0 (t'0,t''0) + sm, sv, sm0, sv0
a0 = [float(x) for x in p["alpha0"]]
tp0, tpp0, daf0 = (a0[0], a0[1], 0.0) if stp else tuple(a0)
sx, sy = (float(t) for t in os.environ.get("TWIST", "0,0").split(","))
h = hopping(Lx, Ly, tp0, tpp0, apbcx=apb, A=2 * np.pi * sx / Lx, Ay=2 * np.pi * sy / Ly); stag = np.array([(-1.0) ** (i % Lx + i // Lx) for i in range(N)])
D = np.zeros((N, N))
for y in range(Ly):
    for x in range(Lx):
        i = x + Lx * y
        for dx, dy, s in ((1, 0, 1.0), (0, 1, -1.0)):
            j = (x + dx) % Lx + Lx * ((y + dy) % Ly); ph = (-1.0) ** ((x + dx) // Lx) if (apb and dx) else 1.0
            D[i, j] += s * ph; D[j, i] += s * ph
if stp:
    P_ = len(p["sm0"]); ax_ = os.environ.get("STRIPE_DIR", "x")
    Pm = np.eye(P_)[np.array([(i % Lx) if ax_ == "x" else (i // Lx) for i in range(N)]) % P_]
    sm_ = Pm @ np.asarray(p["sm0"]); sv_ = Pm @ (np.asarray(p["sv0"]) - np.mean(np.asarray(p["sv0"])))
else:
    sm_ = np.zeros(N); sv_ = np.zeros(N)
def nbar(mu):
    H = np.block([[h + np.diag(daf0 * stag + sm_ * stag + sv_ - mu), d0 * D], [d0 * D, -h.T + np.diag(daf0 * stag + sm_ * stag - sv_ + mu)]])
    e, V = np.linalg.eigh(H); Vo = V[:, :N]
    return np.sum(np.abs(Vo[:N]) ** 2) + N - np.sum(np.abs(Vo[N:]) ** 2)
if d0 == 0.0:   # common gap of both spin spectra
    eu = np.linalg.eigvalsh(h + np.diag((daf0 + sm_) * stag + sv_)); ed = np.linalg.eigvalsh(h + np.diag(-(daf0 + sm_) * stag + sv_))
    m = 0.5 * (max(eu[N0 // 2 - 1], ed[N0 // 2 - 1]) + min(eu[N0 // 2], ed[N0 // 2]))
else:
    lo, hi = -2.0, 2.0
    for _ in range(60):
        m = (lo + hi) / 2; (lo, hi) = (m, hi) if nbar(m) < N0 else (lo, m)
a = [float(x) for x in p["alpha"]]
if stp: a = a + [0.0]                                 # D_AF of H_MF: carried by the stripe profile sm
q = {"alpha": np.array(a + [m, 0.0]), "alpha0": np.array([tp0, tpp0, daf0, m, d0]), "w": np.asarray(p["w"]), "c": np.asarray(p["c"])}
if stp: q.update({k: np.asarray(p[k]) for k in ("sm", "sv", "sm0", "sv0")})
pickle.dump(q, open(fo, "wb")); print("mu0 = %.5f  <N> = %.3f" % (m, nbar(m)), {k: np.round(v, 4).tolist() for k, v in q.items()})
