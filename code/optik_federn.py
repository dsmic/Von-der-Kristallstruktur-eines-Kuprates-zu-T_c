"""Springs of Hg1201 from optics: Drude-Lorentz fit of the in-plane conductivity (E. van Heumen et al., PRB 75, 054522 (2007), table I, 290 K, eV) and condensate omega_ps = 1.2 eV (20 K).
What would our short projection do with springs as soft as the measured ones? Ideal projection (theorem 4), one factor and early / late factors with the linear weights of --rho_fac2.
Conversion: stiffness / t = 0.0284 omega_p^2 (eV^2) (as in notes/review_struktur_tc.md 4.6), t = 0.461 eV. Used in notes/tutorial_feldfaktor.md, section 14. Usage: python optik_federn.py"""
import numpy as np
C, T = .064 / 1.5 ** 2, .461; w = np.linspace(1e-3, 6, 60000); dw = w[1] - w[0]
lor = lambda w0, wp, G: 2 / np.pi * wp ** 2 * G * w ** 2 / ((w0 ** 2 - w ** 2) ** 2 + G ** 2 * w ** 2)   # spectral weight density, integral = wp^2
mir, i14, i25 = lor(.48, 1.34, .9), lor(1.41, .44, .67), lor(2.51, 1.54, 1.78) + lor(3.36, .23, .24) + lor(4.87, 3.92, 2.21); drude = lor(0, 1.5, .13); rs = C * 1.2 ** 2
cut = lambda f, a, b: C * f[(w >= a) & (w < b)].sum() * dw
print(f"total below 1 eV, 290 K: fit {cut(drude + mir + i14 + i25, 0, 1.):.3f} t; integrated conductivity (fig. 10, 5.27e6 / ohm cm^2): {C * 120 / np.pi * 5.27e6 * 1.23984e-4 ** 2:.3f} t")
print(f"condensate {rs:.3f} t; Drude part {C * 1.5 ** 2:.3f}; mid-infrared oscillator {C * 1.34 ** 2:.3f} (below 1 eV {cut(mir, 0, 1.):.3f}); 1.41 eV {C * .44 ** 2:.3f}")
def res(D, l, t):   # D energies in t, l weights (sum = Lambda / 4N) -> errors of rho_a, one factor, two factors, ideal projection
    s = np.linspace(0, t, 401); S = np.exp(-np.outer(s, D)); wt = np.full(401, t / 400); wt[[0, -1]] /= 2; f1 = D * (wt @ S); early = D * ((wt * s / t) @ S); late = f1 - early   # s = projection time still to follow
    e1 = l.sum() - (l @ f1) ** 2 / (l @ f1 ** 2); V = np.stack([early, late]); g = np.linalg.solve((V * l) @ V.T, V @ l); return l @ (1 - f1), e1, l.sum() - (V @ l) @ g, (l @ f1) / (l @ f1 ** 2), g
rest = drude * (w > .065) ; rest = rest * (1.5 ** 2 - 1.2 ** 2) / (rest.sum() * dw)   # Drude weight that does not condense, above the onset at 65 meV (500-600 / cm)
hard = lor(8 * T, 1., 2.); hard *= .030 / C / (hard.sum() * dw)                      # double occupancy of the one-band model (4x4: 0.03 t above 6 t), not in the optical fit
print("\nerrors of rho (t), ideal projection, effective time 0.42           Lambda   rho_a   one    two    two - one   g1    early late")
for nm, f in (("mid-infrared oscillator up to 1.5 eV", mir * (w < 1.5)), ("+ uncondensed Drude weight", mir * (w < 1.5) + rest), ("+ double occupancy of the model", mir * (w < 1.5) + rest + hard), ("mid-infrared + double occupancy", mir * (w < 1.5) + hard)):
    l = C * f[::20] * dw * 20; k = l > 0; a, e1, e2, g1, g = res(w[::20][k] / T, l[k], .42); print(f"  {nm:62s} {l.sum():.3f}   {a:.4f} {e1:.4f} {e2:.4f} {e2 - e1:+.4f}   {g1:.2f}   {g[0]:.1f} {g[1]:.1f}")
E = np.array([1.05, 2.74, 3.54, 4.85, 7.09, 9.65, 13.23]); l = np.array([.0269, .0146, .0099, .0044, .0093, .0148, .0036]); a, e1, e2, g1, g = res(E, l, .354); print(f"  {'4x4 Xu exact springs, time 0.35 (measured two - one -0.0078(9))':62s} {l.sum():.3f}   {a:.4f} {e1:.4f} {e2:.4f} {e2 - e1:+.4f}   {g1:.2f}   {g[0]:.1f} {g[1]:.1f}")
print("  12x12 Xu paired, measured (tau 0.35):                          0.074   0.0138 above one factor     -0.0003(4)  1.24   1.5 1.1")
print("\nweight below 1 eV (2.2 t): Hg1201", f"condensate {rs:.3f} + springs {cut(mir, 0, 1.) + C * .81:.3f}", "| 4x4 Xu exact, below 2 t: 0.059 + 0.027")
