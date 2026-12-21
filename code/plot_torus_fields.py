"""Illustration: 12x6 torus (length x = around the hole, circumference y = around the tube) with A and B for
(a) uniform twist A_x, (b) transverse A_y(x) = A cos(2 pi x/12), (c) longitudinal A_x(x) = A cos(2 pi x/12)."""
import numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
Lx, Ly, R, r = 12, 6, 3.0, 1.15
cA, cBp, cBm, cg = "#2a6fdb", "#d9480f", "#1c7c54", "#9aa0a6"
q = 2 * np.pi / Lx
def P(x, y, s=0.0):
    f, p = 2 * np.pi * x / Lx, 2 * np.pi * y / Ly; rr = r + s
    return np.array([(R + rr * np.cos(p)) * np.cos(f), (R + rr * np.cos(p)) * np.sin(f), rr * np.sin(p)])
def ef(x, y): f = 2 * np.pi * x / Lx; return np.array([-np.sin(f), np.cos(f), 0])
def ep(x, y):
    f, p = 2 * np.pi * x / Lx, 2 * np.pi * y / Ly; return np.array([-np.sin(p) * np.cos(f), -np.sin(p) * np.sin(f), np.cos(p)])
def nrm(x, y):
    f, p = 2 * np.pi * x / Lx, 2 * np.pi * y / Ly; return np.array([np.cos(p) * np.cos(f), np.cos(p) * np.sin(f), np.sin(p)])
cases = [("a) uniformer Twist  A_x = const\n(Drude-Gewicht D, Byers–Yang)", lambda x, y: (1.0, 0.0)),
         ("b) transversal  A_y(x) = A cos(qx)\n(Meißner: Metall 0, SL ρ_s)", lambda x, y: (0.0, np.cos(q * x))),
         ("c) longitudinal  A_x(x) = A cos(qx)\n(reine Eichung, Antwort immer 0)", lambda x, y: (np.cos(q * x), 0.0))]
fig = plt.figure(figsize=(16, 10)); gs = fig.add_gridspec(2, 3, height_ratios=(1.3, 1))
for k, (title, Af) in enumerate(cases):
    ax = fig.add_subplot(gs[0, k], projection="3d"); ax.set_title(title, fontsize=11)
    u, v = np.meshgrid(np.linspace(0, Lx, 60), np.linspace(0, Ly, 30))
    X = np.array([[P(a, b) for a, b in zip(ur, vr)] for ur, vr in zip(u, v)])
    ax.plot_surface(X[..., 0], X[..., 1], X[..., 2], color="#e8eaed", alpha=0.35, linewidth=0, shade=False)
    for y in range(Ly):
        pts = np.array([P(t, y) for t in np.linspace(0, Lx, 120)]); ax.plot(*pts.T, color=cg, lw=0.6)
    for x in range(Lx):
        pts = np.array([P(x, t) for t in np.linspace(0, Ly, 60)]); ax.plot(*pts.T, color=cg, lw=0.6)
    for x in range(Lx):          # A on bond midpoints: x bonds (x+1/2, y), y bonds (x, y+1/2)
        for y in range(Ly):
            ax_, _ = Af(x + 0.5, y); _, ay_ = Af(x, y + 0.5)
            if abs(ax_) > 1e-9:
                p0 = P(x + 0.5, y, 0.02); d = 0.8 * ax_ * ef(x + 0.5, y)
                ax.quiver(*(p0 - d / 2), *d, color=cA, lw=1.8, arrow_length_ratio=0.35)
            if abs(ay_) > 1e-9:
                p0 = P(x, y + 0.5, 0.02); d = 0.8 * ay_ * ep(x, y + 0.5)
                ax.quiver(*(p0 - d / 2), *d, color=cA, lw=1.8, arrow_length_ratio=0.35)
    if k == 0:   # flux through the hole
        ax.quiver(0, 0, -2.2, 0, 0, 4.4, color=cBp, lw=3, arrow_length_ratio=0.12)
        ax.text(0.4, 0.0, 2.5, "Φ = θ (durchs Loch)", color=cBp, fontsize=11)
    if k == 1:   # B normal to the surface on plaquette centres: B = A_y(x+1) - A_y(x)
        for x in range(Lx):
            B = np.cos(q * (x + 1)) - np.cos(q * x)
            for y in range(Ly):
                p0 = P(x + 0.5, y + 0.5, 0.03); d = 1.4 * B * nrm(x + 0.5, y + 0.5)
                ax.quiver(*p0, *d, color=cBp if B > 0 else cBm, lw=1.3, arrow_length_ratio=0.3)
    ax.set_box_aspect((1, 1, 0.45), zoom=1.55); ax.set_xlim(-4.3, 4.3); ax.set_ylim(-4.3, 4.3); ax.set_zlim(-2.2, 2.2)
    ax.view_init(elev=32, azim=-60); ax.set_axis_off()
    # flat, unrolled lattice
    ax2 = fig.add_subplot(gs[1, k])
    Bp = np.zeros((Ly, Lx))
    for x in range(Lx):
        for y in range(Ly):   # circulation around plaquette (x..x+1, y..y+1)
            Bp[y, x] = Af(x + 0.5, y)[0] + Af(x + 1, y + 0.5)[1] - Af(x + 0.5, y + 1)[0] - Af(x, y + 0.5)[1]
    vmax = 0.6
    ax2.imshow(Bp, origin="lower", extent=(0, Lx, 0, Ly), cmap="PuOr_r", norm=TwoSlopeNorm(0, -vmax, vmax), alpha=0.55)
    for x in range(Lx + 1): ax2.axvline(x, color=cg, lw=0.6)
    for y in range(Ly + 1): ax2.axhline(y, color=cg, lw=0.6)
    for x in range(Lx):
        for y in range(Ly):
            ax_, _ = Af(x + 0.5, y); _, ay_ = Af(x, y + 0.5)
            if abs(ax_) > 1e-9: ax2.annotate("", (x + 0.5 + 0.35 * ax_, y), (x + 0.5 - 0.35 * ax_, y), arrowprops=dict(arrowstyle="->", color=cA, lw=1.5))
            if abs(ay_) > 1e-9: ax2.annotate("", (x, y + 0.5 + 0.35 * ay_), (x, y + 0.5 - 0.35 * ay_), arrowprops=dict(arrowstyle="->", color=cA, lw=1.5))
    if k == 1:
        for x in range(Lx):
            if abs(Bp[0, x]) > 0.05:
                for y in range(Ly): ax2.text(x + 0.5, y + 0.5, "⊙" if Bp[y, x] > 0 else "⊗", ha="center", va="center", fontsize=11, color=cBp if Bp[y, x] > 0 else cBm)
    note = {0: "B = 0 auf der Fläche;\nnur Fluss Φ durchs Loch", 1: "B ⊥ Fläche (⊙ heraus, ⊗ hinein)\nq = 2π/12 ≈ 0.52", 2: "B = 0 überall: A = ∇χ\n(umeichbar → keine Energie)"}[k]
    ax2.set_title(note, fontsize=10); ax2.set_xlim(-0.3, Lx + 0.3); ax2.set_ylim(-0.3, Ly + 0.3); ax2.set_aspect("equal")
    ax2.set_xlabel("x: Längsrichtung (12, um das Loch)"); ax2.set_ylabel("y: Umfang (6, um das Rohr)")
fig.text(0.5, 0.01, "Blau: A auf den Bindungen (Pfeillänge ∝ Phase).  Rot/Grün bzw. Fläche: B = Umlauf von A um die Plakette (⊥ zur Fläche).",
         ha="center", fontsize=10)
fig.tight_layout(rect=(0, 0.03, 1, 1)); fig.savefig("plots/torus_fields.png", dpi=110)
