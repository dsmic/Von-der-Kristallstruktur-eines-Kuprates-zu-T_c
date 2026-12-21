import sys, numpy as np, re
d = sys.argv[1]
A = np.loadtxt(d + '/dir-model/zvo_geom.dat', max_rows=3)   # lattice vectors (rows)
def readmat(f):
    out = {}; R = None
    for l in open(f):
        s = l.split()
        if not s or l.startswith('#'): continue
        if len(s) == 3: R = tuple(int(x) for x in s)
        elif len(s) == 4 and s[0] == '1' and s[1] == '1': out[R] = float(s[2])
    return out
W = readmat(d + '/dir-intW/dat.Wmat'); V = readmat(d + '/dir-intW/dat.Vmat')
hr = {}
for l in open(d + '/dir-model/zvo_hr.dat'):
    s = l.split()
    if len(s) == 7 and s[0].lstrip("-").isdigit(): hr[tuple(int(x) for x in s[:3])] = float(s[5])
a = np.linalg.norm(A[0][:2]) if abs(A[0][2]) < 1e-6 else None
def cart(R): return np.array(R) @ A
res = {}
for R in W:
    c = cart(R); res.setdefault(tuple(np.round(c, 3)), R)
# in-plane shells in units of in-plane lattice const
ain = min(np.linalg.norm(cart(R)) for R in W if np.linalg.norm(cart(R)) > 1e-6 and abs(cart(R)[2]) < 1e-6)
print('a_inplane', round(ain, 4))
for lab, (x, y) in [('onsite', (0, 0)), ('(1,0)', (1, 0)), ('(1,1)', (1, 1)), ('(2,0)', (2, 0)), ('(2,1)', (2, 1))]:
    tgt = np.array([x * ain, y * ain, 0.])
    R = [R for R in W if np.linalg.norm(cart(R) - tgt) < 1e-3][0]
    print(f'{lab:7s} R={R}  t={hr.get(R, float("nan")):+.4f}  V_bare={V[R]:.3f}  W_cRPA={W[R]:.3f} eV')
