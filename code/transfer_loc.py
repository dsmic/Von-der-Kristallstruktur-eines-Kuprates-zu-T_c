"""Transfer a LOCAL SBP state (nqs_sbp_loc.py --local R, window format) from a PBC lattice Lx0 x Ly0 (no twist)
to another lattice Lx x Ly with total twist offsets phx, phy (multiples of pi), for an evaluation/start on the new lattice.

Window weights (attn, W, backgrounds, dense layers, lam) do not depend on the lattice size and are copied. Gauge: the
code uses the uniform gauge, f_ij = e^{i Q r_j} e^{i a0.(r_i-r_j)} f_phys(r_i-r_j), a0 = (phx/Lx, phy/Ly), Q = 2 a0
(the Q factor is in the code). Hence the displacement-indexed parts of the pair function get the phase e^{i a0.r'},
r' = actual displacement (nearest image for f0, window offset for W). W_bg (far background) gets no phase.
f0 (lattice-size dependent, ODLRO):
  default : f0_phys(r') of the source for |dx'| <= Lx0/2, |dy'| <= Ly0/2 (nearest image), 0 beyond
  --seed  : free d-wave BCS seed of the TARGET lattice (as f0_init, --dw), times the complex scale c that fits the
            source seed best to the source f0 (prints the relative residual = how BCS-like the learned f0 is)
--nophase : no gauge phases (test whether they matter).
--bgscale : multiply attn_bg by nfar(source)/nfar(target). attn_bg acts on EVERY displacement class outside the window and the
            attention is an unnormalized sum, so the background field grows with the number of far classes (12x6: 44,
            16x8: 99 for R=3); the rescaling keeps the background field per site (mean pooling) fixed.
Usage: python transfer_loc.py in.mpack Lx0 Ly0 Lx Ly R phx phy out.mpack [--nophase] [--bgscale] [--seed DW TP TPP NUP0 NUP]"""
import sys, numpy as np, flax.serialization as fs

av = sys.argv
src, Lx0, Ly0, Lx, Ly, R, phx, phy, dst = av[1], *map(int, av[2:6]), float(av[6]), float(av[7]), float(av[8]), av[9]
nophase = "--nophase" in av
a0 = np.zeros(2) if nophase else np.array([phx / Lx, phy / Ly])
ri = int(np.floor(R))
OFFS = np.array([(ox, oy) for oy in range(-ri, ri + 1) for ox in range(-ri, ri + 1) if ox * ox + oy * oy <= R * R + 1e-9])

d = fs.msgpack_restore(open(src, "rb").read()); p = d["params"]
W = np.array(p["W"]); assert W.shape[1] == len(OFFS), ("W is not in window format for R", W.shape, len(OFFS))
ph = np.exp(1j * OFFS @ a0)[:, None]                         # (NW, 1)
Wc = (W[0] + 1j * W[1]) * ph; p["W"] = np.stack([Wc.real, Wc.imag])

F = np.array(p["f0"]); f_src = (F[0] + 1j * F[1]).reshape(Ly0, Lx0)   # class index dx + Lx0*dy
assert F.shape[1] == Lx0 * Ly0


def nearest(v, L):
    return np.where(v <= L // 2, v, v - L)


X, Y = np.meshgrid(np.arange(Lx), np.arange(Ly))             # target class (dx, dy) = (X, Y), index X + Lx*Y
DX, DY = nearest(X, Lx), nearest(Y, Ly)
phase = np.exp(1j * (a0[0] * DX + a0[1] * DY))


def seed(Lx_, Ly_, ax, ay, dw, tp, tpp, nup):   # = f0_init of nqs_sbp_loc.py without noise
    xy = np.array([[x, y] for y in range(Ly_) for x in range(Lx_)])
    kx = 2 * np.pi * np.arange(Lx_) / Lx_; ky = 2 * np.pi * np.arange(Ly_) / Ly_
    K = np.array([[u, v] for v in ky for u in kx]); cx, cy = np.cos(K[:, 0] - ax), np.cos(K[:, 1] - ay)
    eps = -2 * (cx + cy) - 4 * tp * cx * cy - 2 * tpp * (2 * cx ** 2 - 1 + 2 * cy ** 2 - 1)
    mu = np.sort(eps)[nup - 1]; gk = 1 / (1 + np.exp((eps - mu) / 0.5))
    mu = 0.5 * (np.sort(eps)[nup - 1] + np.sort(eps)[nup]); xi = eps - mu
    dk = dw * (cx - cy) + 0.02
    gd = dk / (xi + np.sqrt(xi ** 2 + dk ** 2)); gk = gd * np.abs(gk).max() / np.abs(gd).max()
    return (np.exp(1j * xy @ K.T) * gk).sum(1) / (Lx_ * Ly_)


if "--seed" in av:
    i = av.index("--seed"); dw, tp, tpp = map(float, av[i + 1:i + 4]); nup0, nup = int(av[i + 4]), int(av[i + 5])
    s0 = seed(Lx0, Ly0, 0.0, 0.0, dw, tp, tpp, nup0); fs0 = f_src.reshape(-1)
    c = np.vdot(s0, fs0) / np.vdot(s0, s0)
    print(f"seed fit on source: c = {c:.4f}, relative residual |f0 - c seed| / |f0| = {np.linalg.norm(fs0 - c * s0) / np.linalg.norm(fs0):.3f}")
    f_new = c * seed(Lx, Ly, phx / Lx, phy / Ly, dw, tp, tpp, nup)   # the seed carries its own twist phases
else:
    inside = (np.abs(DX) <= Lx0 // 2) & (np.abs(DY) <= Ly0 // 2)
    f_new = np.where(inside, f_src[DY % Ly0, DX % Lx0] * phase, 0.0).reshape(-1)
    print(f"f0: {inside.sum()}/{Lx * Ly} classes from the source, rest 0; "
          f"norm share kept {np.linalg.norm(f_new) / np.linalg.norm(f_src):.3f} (source norm 1)")
p["f0"] = np.stack([f_new.real, f_new.imag])
if "--bgscale" in av:
    nfar = lambda Lx_, Ly_: Lx_ * Ly_ - len({(ox % Lx_) + Lx_ * (oy % Ly_) for ox, oy in OFFS})
    sc = nfar(Lx0, Ly0) / nfar(Lx, Ly); nl = 0
    for k, v in p.items():
        if isinstance(v, dict) and "attn_bg" in v:
            v["attn_bg"] = np.array(v["attn_bg"]) * sc; nl += 1
    print(f"attn_bg x {sc:.4f} (nfar {nfar(Lx0, Ly0)} -> {nfar(Lx, Ly)}) in {nl} layers")
open(dst, "wb").write(fs.msgpack_serialize(d))
print(f"{src} ({Lx0}x{Ly0}) -> {dst} ({Lx}x{Ly}, phx={phx:.4f}, phy={phy:.4f}, phases {'off' if nophase else 'on'})")
