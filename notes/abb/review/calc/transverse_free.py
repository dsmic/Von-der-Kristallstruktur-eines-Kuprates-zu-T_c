# 14.12.2026: feasibility of the transverse-response test (review idea 6) on small clusters.
# Free fermions and fixed-gap d-wave BdG on Lx x Ly (PBC), Hg hopping t=1, t'=-0.19, t''=0.18.
# A_x(y) = A cos(q y) (q = 2pi m/Ly, transverse) vs uniform A_x (longitudinal). rho from E = E0 + c * rho * A^2,
# normalized so that rho_T(q->0) and rho_L are directly comparable (cos^2 average 1/2).
import numpy as np, sys
tp, tpp = -0.19, 0.18
def bonds(Lx, Ly):
    B = []
    for x in range(Lx):
        for y in range(Ly):
            i = x * Ly + y
            for dx, dy, t in [(1,0,1.),(0,1,1.),(1,1,tp),(1,-1,tp),(2,0,tpp),(0,2,tpp)]:
                j = ((x+dx) % Lx) * Ly + (y+dy) % Ly
                B.append((i, j, t, dx, y + dy/2))   # x-extent dx, bond midpoint y
    return B
def hop(Lx, Ly, A, q, B):
    N = Lx*Ly; H = np.zeros((N, N), complex)
    for i, j, t, dx, ym in B:
        ph = np.exp(1j * A * dx * (np.cos(q*ym) if q is not None else 1.0))
        H[i, j] += -t * ph; H[j, i] += -t * np.conj(ph)
    return H
def dwave(Lx, Ly, D):
    N = Lx*Ly; P = np.zeros((N, N))
    for x in range(Lx):
        for y in range(Ly):
            i = x*Ly+y
            for dx, dy, s in [(1,0,1.),(0,1,-1.)]:
                j = ((x+dx) % Lx)*Ly + (y+dy) % Ly
                P[i, j] += D*s/2; P[j, i] += D*s/2   # Delta_k = D (cos kx - cos ky)
    return P
def E_free(H, n):
    return 2 * np.linalg.eigvalsh(H)[:n].sum()
def E_bdg(H, P, mu):
    N = len(H); M = np.block([[H - mu*np.eye(N), P], [P.conj().T, -(H.conj() - mu*np.eye(N))]])
    w = np.linalg.eigvalsh(M); return w[w < 0].sum() + np.trace(H - mu*np.eye(N)).real
def rho(Efun, Lx, Ly, B, q, A=0.02):
    E0 = Efun(hop(Lx, Ly, 0, q, B)); E1 = Efun(hop(Lx, Ly, A, q, B))
    fac = 1.0 if q is None else 0.5
    return (E1 - E0) / (A*A * fac) / (Lx*Ly)
for Lx, Ly, n in [(12, 6, 31), (12, 12, 64), (16, 16, 108), (24, 24, 255)]:
    B = bonds(Lx, Ly); qs = [2*np.pi*m/Ly for m in (1, 2)]
    rl = rho(lambda H: E_free(H, n), Lx, Ly, B, None)
    rt = [rho(lambda H: E_free(H, n), Lx, Ly, B, q) for q in qs]
    line = f"{Lx}x{Ly} n={2*n/(Lx*Ly):.3f}  free: rho_L {rl:.4f}  rho_T(q1,q2)/rho_L {rt[0]/rl:.3f} {rt[1]/rl:.3f}"
    if Lx*Ly <= 256:
        e = np.linalg.eigvalsh(hop(Lx, Ly, 0, None, B)); mu = (e[n-1] + e[n]) / 2
        for D in (0.1, 0.3):
            P = dwave(Lx, Ly, D)
            bl = rho(lambda H: E_bdg(H, P, mu), Lx, Ly, B, None)
            bt = [rho(lambda H: E_bdg(H, P, mu), Lx, Ly, B, q) for q in qs]
            line += f" | BdG D={D}: rho_L {bl:.4f} T/L {bt[0]/bl:.3f} {bt[1]/bl:.3f}"
    print(line, flush=True)
