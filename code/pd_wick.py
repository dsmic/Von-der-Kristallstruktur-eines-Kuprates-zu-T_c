"""Free-fermion (Wick) baseline for the d-wave pair correlation P_d(r) exactly as nqs_sbp.py --pair measures it
(uniform gauge, phase phy/Ly per y bond, no gauge factors in the pair operator), plus a gauge-covariant version
with Wilson factor e^{-i s AY (y_i + y_j)} on b+_{ij} (unwrapped y). Open shells: ensemble average over the shell.
Usage: python code/pd_wick.py Lx Ly N tp tpp phy_over_pi [nqs.json] [--phx phx_over_pi]
"""
import sys
import numpy as np

phx = 0.0
if '--phx' in sys.argv:
    k = sys.argv.index('--phx'); phx = float(sys.argv[k + 1]) * np.pi; del sys.argv[k:k + 2]
Lx, Ly, N = map(int, sys.argv[1:4]); tp, tpp, phy = float(sys.argv[4]), float(sys.argv[5]), float(sys.argv[6]) * np.pi
Ns = Lx * Ly; AY = phy / Ly; AX = phx / Lx
site = lambda x, y: (x % Lx) + Lx * (y % Ly)
h = np.zeros((Ns, Ns), complex)
for x in range(Lx):
    for y in range(Ly):
        i = site(x, y)
        for dx, dy, t in [(1, 0, 1.0), (0, 1, 1.0), (1, 1, tp), (1, -1, tp), (2, 0, tpp), (0, 2, tpp)]:
            if t == 0:
                continue
            j = site(x + dx, y + dy); ph = np.exp(1j * (AX * dx + AY * dy))
            h[j, i] += -t * ph; h[i, j] += -t * np.conj(ph)       # -t ph c+_j c_i + h.c.
e, V = np.linalg.eigh(h)
ef = e[N - 1]; occ = (e < ef - 1e-9).astype(float); shell = abs(e - ef) < 1e-9
occ[shell] = (N - occ.sum()) / shell.sum()
G = (V.conj() * occ) @ V.T            # G[i,k] = <c+_i c_k> = sum_n occ phi_n(i)^* phi_n(k)
nsh = N - int((e < ef - 1e-9).sum())
print(f"closed shell, gap {e[N] - e[N - 1]:.3f}" if nsh == shell.sum() else f"open shell: {nsh} of {shell.sum()} states")
if len(sys.argv) > 7:   # uncorrelated P_d-bar from the NQS one-body G(r) stored in a --pair json (translation invariant)
    import json
    g = json.load(open(sys.argv[7]))["G"]; g = np.array(g[0]) + 1j * np.array(g[1])
    xy = [(i % Lx, i // Lx) for i in range(Ns)]
    G = np.array([[g[(xy[k][0] - xy[i][0]) % Lx, (xy[k][1] - xy[i][1]) % Ly] for k in range(Ns)] for i in range(Ns)])
    print("using NQS G(r) from", sys.argv[7], " n/spin/site =", G[0, 0].real)
nbr = [(1, 0, 1), (-1, 0, 1), (0, 1, -1), (0, -1, -1)]


def P(rx, ry, s):
    tot = 0
    for x in range(Lx):
        for di in nbr:
            for dj in nbr:
                i, j = site(x, 0), site(x + di[0], di[1])
                k, l = site(x + rx, ry), site(x + rx + dj[0], ry + dj[1])
                w = 0.25 * di[2] * dj[2] * np.exp(-1j * s * (AY * (di[1] - (2 * ry + dj[1])) + AX * ((2 * x + di[0]) - (2 * (x + rx) + dj[0]))))
                tot += w * (G[i, k] * G[j, l] + G[i, l] * G[j, k])
    return tot / Lx


rlist = [(0, d) for d in range(2, Ly // 2 + 1)] + [(2, 0), (2, 2)]
if len(sys.argv) > 7 and "pair" in json.load(open(sys.argv[7])):   # all displacements measured in the json, plus V = P_d - P_d-bar
    pj = json.load(open(sys.argv[7]))["pair"]; rlist = [tuple(map(int, k.split(","))) for k in pj]
for rx, ry in rlist:
    if len(sys.argv) > 7 and "pair" in json.load(open(sys.argv[7])):
        m, _, err = pj[f"{rx},{ry}"]; pb = complex(P(rx, ry, 0)).real
        print(f"V({rx},{ry}) = P_d - P_d-bar = {m:.5f} - {pb:.5f} = {m - pb:.4f}({err:.4f})")
    print(f"P_d({rx},{ry}): code {complex(P(rx, ry, 0)):.5f}   gauge+ {complex(P(rx, ry, 1)):.5f}   gauge- {complex(P(rx, ry, -1)):.5f}")
