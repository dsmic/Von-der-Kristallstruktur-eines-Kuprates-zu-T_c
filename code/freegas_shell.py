"""Free-fermion shell check at n = 7/8 (Nup = Ndn = 7/16 * Ns) on periodic Lx x Ly clusters with a twist.
For each cluster: degeneracy of the partially filled level at zero twist (open/closed shell), HOMO-LUMO gap,
E(A)/N for a twist A per bond along x (total phi = Lx*A) and along the diagonal, and the twist that minimizes E.
Usage: python code/freegas_shell.py
"""
import numpy as np


def levels(Lx, Ly, ax, ay):
    kx = (2 * np.pi * np.arange(Lx)) / Lx + ax
    ky = (2 * np.pi * np.arange(Ly)) / Ly + ay
    return np.sort((-2 * (np.cos(kx)[:, None] + np.cos(ky)[None, :])).ravel())


def e_free(Lx, Ly, n, ax=0.0, ay=0.0):
    e = levels(Lx, Ly, ax, ay)
    return 2 * e[:n].sum()          # both spins


for Lx, Ly in [(4, 4), (4, 8), (8, 4), (6, 8), (8, 8), (4, 16), (8, 12), (12, 12), (8, 16), (16, 16)]:
    Ns = Lx * Ly; n = 7 * Ns // 16
    if 7 * Ns % 16:
        continue
    e = levels(Lx, Ly, 0, 0)
    ef = e[n - 1]; deg = int(np.sum(abs(e - ef) < 1e-9)); filled = int(np.sum(e[:n] > ef - 1e-9))
    gap = e[n] - e[n - 1]
    A = np.linspace(0, np.pi / Lx, 61)           # total twist phi up to pi along x
    Ex = np.array([e_free(Lx, Ly, n, a, 0) for a in A]) / Ns
    i = np.argmin(Ex)
    # 2D twist grid over the Brillouin-zone offsets (phi_x, phi_y in [0, 2pi/L))
    gx = np.linspace(0, 2 * np.pi / Lx, 41); gy = np.linspace(0, 2 * np.pi / Ly, 41)
    E2 = np.array([[e_free(Lx, Ly, n, a, b) for b in gy] for a in gx]) / Ns
    j = np.unravel_index(np.argmin(E2), E2.shape)
    curv0 = (Ex[1] - Ex[0]) / A[1] ** 2 * 2 / 4      # E''(0)/(4) per site from the first step
    print(f"{Lx:2d}x{Ly:<2d} N/spin={n:3d} level eps_F={ef:+.3f}: {filled}/{deg} filled, gap={gap:.3f} | "
          f"E(0)/N={Ex[0]:.4f}, rho0(free,A->0)={curv0:+.3f}, min along x at phi={Lx * A[i]:.2f} (dE/N={Ex[i] - Ex[0]:+.4f}) | "
          f"2D min at phi=({Lx * gx[j[0]]:.2f},{Ly * gy[j[1]]:.2f}) dE/N={E2[j] - Ex[0]:+.4f}, twist-avg E/N={E2.mean():.4f}")

print("\nreference twists (phi_x, phi_y) with a closed free shell: gap and free rho (E''/4 per site, along x and y)")
for Lx, Ly in [(4, 4), (4, 8), (8, 8), (4, 16), (12, 12), (16, 16)]:
    Ns = Lx * Ly; n = 7 * Ns // 16; best = []
    for px in np.linspace(0, np.pi, 9):
        for py in np.linspace(0, np.pi, 9):
            e = levels(Lx, Ly, px / Lx, py / Ly)
            best.append((e[n] - e[n - 1], px, py))
    best.sort(reverse=True)
    for g, px, py in best[:2]:
        h = 1e-3
        rx = (e_free(Lx, Ly, n, (px) / Lx + h, py / Ly) + e_free(Lx, Ly, n, px / Lx - h, py / Ly) - 2 * e_free(Lx, Ly, n, px / Lx, py / Ly)) / h**2 / (4 * Ns)
        ry = (e_free(Lx, Ly, n, px / Lx, py / Ly + h) + e_free(Lx, Ly, n, px / Lx, py / Ly - h) - 2 * e_free(Lx, Ly, n, px / Lx, py / Ly)) / h**2 / (4 * Ns)
        print(f"{Lx:2d}x{Ly:<2d} phi=({px:.2f},{py:.2f}) gap={g:.3f} rho_x={rx:.3f} rho_y={ry:.3f} E/N={e_free(Lx, Ly, n, px / Lx, py / Ly) / Ns:.4f}")
