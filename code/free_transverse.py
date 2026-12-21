"""Free fermions (U=0), T=0 closed-shell Slater state: static response to A_x(y) = A cos(q y) (q = 2 pi m / Ly; m = 0: uniform twist).
E'' = 2 spins x [ sum_occ <i|d2h|i> + 2 sum_{i occ, a unocc} |<a|dh|i>|^2 / (e_i - e_a) ]  (2nd-order perturbation theory, exact for U=0).
rho(m) = E'' / (4 N <f^2>), <f^2> = 1 (m=0) or 1/2 -> same normalisation as --rho_a (rho = d<J>/dA / 4N).
Metal in the thermodynamic limit: rho_T(q->0) -> 0 (para cancels dia), uniform D finite; superconductor: both equal."""
import sys, numpy as np
sys.path.insert(0, __import__("os").path.join(__import__("os").path.dirname(__import__("os").path.abspath(__file__)), "..", "vafqmc"))
from vafqmc import hopping

def response(Lx, Ly, m_occ, tp, tpp, apbcx=False, apbcy=False, ms=(0, 1, 2)):
    N = Lx * Ly; y = np.arange(N) // Lx
    h0 = hopping(Lx, Ly, tp, tpp, apbcx=apbcx, apbcy=apbcy)
    dhx = hopping(Lx, Ly, tp, tpp, apbcx=apbcx, apbcy=apbcy, deriv=True, ddir="x")
    dhy = hopping(Lx, Ly, tp, tpp, apbcx=apbcx, apbcy=apbcy, deriv=True, ddir="y")
    nz = np.abs(h0) > 0; den = np.where(nz, h0, 1.0)
    DX = np.where(nz, np.imag(dhx / den), 0.0); DY = np.where(nz, np.imag(dhy / den), 0.0)
    ymid = y[None, :] + DY / 2.0                       # element [j, i]: hop i -> j, midpoint y_i + dy/2
    e, v = np.linalg.eigh(h0); occ, un = v[:, :m_occ], v[:, m_occ:]
    gap = e[m_occ] - e[m_occ - 1]; out = {}
    for m in ms:
        f = np.ones_like(ymid) if m == 0 else np.cos(2 * np.pi * m * ymid / Ly)
        dh = 1j * DX * f * h0; d2h = -(DX * f) ** 2 * h0
        dia = np.real(np.trace(occ.conj().T @ d2h @ occ))
        M = un.conj().T @ dh @ occ
        para = 2 * np.sum(np.abs(M) ** 2 / (e[None, :m_occ] - e[m_occ:, None]))
        f2 = 1.0 if m == 0 else 0.5
        out[m] = 2 * (dia + para) / (4 * N * f2)
    return gap, out

H = dict(tp=-0.19, tpp=0.18)
cases = [("12x6 30/spin APBC-x", 12, 6, 30, dict(apbcx=True)), ("16x8 54/spin APBC-y", 16, 8, 54, dict(apbcy=True)),
         ("16x16 107/spin PBC", 16, 16, 107, {}), ("8x6 20/spin APBC-xy", 8, 6, 20, dict(apbcx=True, apbcy=True)),
         ("32x32 434/spin PBC (n 0.848)", 32, 32, 434, {})]
for name, Lx, Ly, m, bc in cases:
    gap, r = response(Lx, Ly, m, **H, **bc)
    print(f"{name:30s} gap {gap:.3f}  D(uniform) {r[0]:.4f}  rho_T(q=2pi/Ly) {r[1]:.4f} ({r[1]/r[0]:.2f} D)  rho_T(2q) {r[2]:.4f} ({r[2]/r[0]:.2f} D)")
