"""Start state for another lattice from a FULL SBP state (nqs_sbp.py): map the displacement-indexed parameters by
nearest image, keep all size-independent weights (embedding, dense layers, LayerNorm, lam, y_im).

Gauge (uniform gauge, see transfer_loc.py): physical pair-function parts f0_phys(r) = e^{-i a0_src.r} f0_src[class(r)],
same for W (complex W[0] + i W[1]); attn carries no phase. Target: X_tgt[class] = mean over the nearest images r' of the
target class of e^{i a0_tgt.r'} X_phys(r') (several images only for |dx| = Lx/2 or |dy| = Ly/2).
Source images: nearest image on the source torus; displacements outside the source range (|dx| > Lx0/2 or |dy| > Ly0/2):
attn -> mean of the source attn over classes with distance > 3 (flat background), W -> 0, f0 -> 0.
--seedf0: leave f0 out (the target run keeps its own d-wave seed --dw).
Slater states (nqs_sbp.py --slater, params Bu/Bd, no W/f0) are detected automatically; then --slater N0 N tp tpp is required
(particles per spin source/target, hoppings for the free level order): each target orbital (plane wave, physical momentum
q = K - a0) gets the Bu/Bd row of the occupied source orbital with the nearest physical momentum (torus distance); the
modulation B has no position index, so no gauge phase. attn, jas and all size-independent weights as for SBP. (14.12.2026)
Usage: python transfer_full.py in.mpack Lx0 Ly0 phx0 phy0 Lx Ly phx phy out.mpack [--seedf0] [--slater N0 N tp tpp]"""
import sys, numpy as np, flax.serialization as fs

av = sys.argv
src, (Lx0, Ly0), (px0, py0), (Lx, Ly), (px, py), dst = av[1], map(int, av[2:4]), map(float, av[4:6]), map(int, av[6:8]), map(float, av[8:10]), av[10]
a0s, a0t = np.array([px0 / Lx0, py0 / Ly0]), np.array([px / Lx, py / Ly])


def images(dx, dy, L1, L2):   # nearest images of class (dx, dy) on an L1 x L2 torus
    xs = [dx - L1 * n for n in (-1, 0, 1) if abs(dx - L1 * n) <= L1 / 2]
    ys = [dy - L2 * n for n in (-1, 0, 1) if abs(dy - L2 * n) <= L2 / 2]
    return [(x, y) for x in xs for y in ys]


def phys(arr, rx, ry, phase):   # source value at actual displacement (rx, ry) (last axis = class), None outside
    if abs(rx) > Lx0 / 2 or abs(ry) > Ly0 / 2:
        return None
    v = arr[..., (rx % Lx0) + Lx0 * (ry % Ly0)]
    return v * np.exp(-1j * (a0s @ (rx, ry))) if phase else v


def remap(arr, phase, fill):   # arr (..., Ns0) -> (..., Ns)
    out = np.zeros(arr.shape[:-1] + (Lx * Ly,), complex if phase else arr.dtype); nout = 0
    for dy in range(Ly):
        for dx in range(Lx):
            vals = []
            for rx, ry in images(dx, dy, Lx, Ly):
                v = phys(arr, rx, ry, phase)
                if v is None:
                    v = fill; nout += 1
                vals.append(v * np.exp(1j * (a0t @ (rx, ry))) if phase else v)
            out[..., dx + Lx * dy] = np.mean(vals, axis=0)
    return out, nout


d = fs.msgpack_restore(open(src, "rb").read()); p = d["params"]
idx = np.arange(Lx0 * Ly0); ddx = np.minimum(idx % Lx0, Lx0 - idx % Lx0); ddy = np.minimum(idx // Lx0, Ly0 - idx // Lx0)
far = np.hypot(ddx, ddy) > 3
for k, v in p.items():
    if isinstance(v, dict) and "attn" in v:
        a = np.array(v["attn"]); v["attn"], n = remap(a, False, a[..., far].mean(-1)); print(k, "attn", a.shape, "->", v["attn"].shape, f"({n} images filled)")


def occ_q(L1, L2, a0, n, tp, tpp):   # physical momenta of the n lowest plane-wave orbitals in the order of pw_orbitals
    kx = 2 * np.pi * np.arange(L1) / L1; ky = 2 * np.pi * np.arange(L2) / L2
    K = np.array([[u, v] for v in ky for u in kx]); cx, cy = np.cos(K[:, 0] - a0[0]), np.cos(K[:, 1] - a0[1])
    eps = -2 * (cx + cy) - 4 * tp * cx * cy - 2 * tpp * (2 * cx ** 2 - 1 + 2 * cy ** 2 - 1)
    o = np.argsort(eps, kind="stable"); return K[o[:n]] - a0


if "Bu" in p:
    i = av.index("--slater"); N0, N1, tp, tpp = int(av[i + 1]), int(av[i + 2]), float(av[i + 3]), float(av[i + 4])
    qs, qt = occ_q(Lx0, Ly0, a0s, N0, tp, tpp), occ_q(Lx, Ly, a0t, N1, tp, tpp)
    dq = (qt[:, None, :] - qs[None, :, :] + np.pi) % (2 * np.pi) - np.pi; m = np.argmin((dq ** 2).sum(-1), axis=1)
    print("orbital map: max |dq| =", float(np.sqrt((dq[np.arange(N1), m] ** 2).sum(-1)).max()))
    for k in ("Bu", "Bd"):
        p[k] = np.array(p[k])[:, m, :]; print(k, "->", p[k].shape)
    open(dst, "wb").write(fs.msgpack_serialize(d)); print(f"{src} ({Lx0}x{Ly0}, a0 {a0s}) -> {dst} ({Lx}x{Ly}, a0 {a0t}) [slater]"); sys.exit(0)
W = np.array(p["W"]); Wc, n = remap(np.moveaxis(W[0] + 1j * W[1], 0, -1), True, 0.0); Wc = np.moveaxis(Wc, -1, 0)
p["W"] = np.stack([Wc.real, Wc.imag]); print("W", W.shape, "->", p["W"].shape, f"({n} images zero)")
if "--seedf0" in av:
    del p["f0"]; print("f0 left out (target seed)")
else:
    F = np.array(p["f0"]); f, n = remap(F[0] + 1j * F[1], True, 0.0); p["f0"] = np.stack([f.real, f.imag]); print("f0", F.shape, "->", p["f0"].shape, f"({n} images zero)")
open(dst, "wb").write(fs.msgpack_serialize(d))
print(f"{src} ({Lx0}x{Ly0}, a0 {a0s}) -> {dst} ({Lx}x{Ly}, a0 {a0t})")
