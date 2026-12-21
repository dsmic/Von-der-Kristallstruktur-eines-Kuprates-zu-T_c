"""Spin- und Ladungsstrukturfaktor aus Samples (|psi|^2) eines nqs_sbp --symdump-npz (x: (S, 2N), Platz i = x + Lx*y).
S(q) = <|sum_r e^{iqr} Sz_r|^2>/N,  N(q) = <|sum_r e^{iqr} (n_r - n)|^2>/N.  Usage: struct_fac.py file_sym.npz"""
import sys
import numpy as np
d = np.load(sys.argv[1]); X = d["x"].astype(float); Lx, Ly = int(d["Lx"]), int(d["Ly"]); N = Lx * Ly
X = (X > 0).astype(float) if X.min() < 0 else X          # occupations 0/1 (NetKet may store -1/+1 or 0/1)
nu, nd = X[:, :N], X[:, N:]
sz = 0.5 * (nu - nd); rho = nu + nd; rho -= rho.mean()
xs, ys = np.arange(N) % Lx, np.arange(N) // Lx
def sf(A):
    out = np.zeros((Lx, Ly))
    for m in range(Lx):
        for n in range(Ly):
            ph = np.exp(1j * (2 * np.pi * m / Lx * xs + 2 * np.pi * n / Ly * ys))
            out[m, n] = np.mean(np.abs(A @ ph) ** 2) / N
    return out
S, C = sf(sz), sf(rho)
err = lambda A, F, m, n: np.std(np.abs(A @ np.exp(1j * (2*np.pi*m/Lx*xs + 2*np.pi*n/Ly*ys))) ** 2 / N) / np.sqrt(len(A))
print(f"{sys.argv[1]}: {len(X)} Samples, {Lx}x{Ly}, n = {(nu+nd).sum(1).mean()/N:.4f}")
for name, A, F in [("S(q) Spin", sz, S), ("N(q) Ladung", rho, C)]:
    F2 = F.copy(); F2[0, 0] = -1
    top = np.dstack(np.unravel_index(np.argsort(-F2.ravel())[:6], F.shape))[0]
    print(name, "  groesste:", ", ".join(f"q=({m}/{Lx},{n}/{Ly})*2pi: {F[m,n]:.3f}+-{err(A,F,m,n):.3f}" for m, n in top))
    print("   Zeile qy=pi (n=Ly/2):" if Ly % 2 == 0 else "", " ".join(f"{F[m, Ly//2]:.3f}" for m in range(Lx)))
    print("   Zeile qy=0:          ", " ".join(f"{F[m, 0]:.3f}" for m in range(Lx)))
    print("   Spalte qx=0 / qx=pi: ", " ".join(f"{F[0, n]:.3f}" for n in range(Ly)), " | ", " ".join(f"{F[Lx//2, n]:.3f}" for n in range(Ly)))
