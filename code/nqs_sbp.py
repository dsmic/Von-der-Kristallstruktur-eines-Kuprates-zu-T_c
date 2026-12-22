"""VMC with a symmetric backflow-pairing (SBP) transformer ansatz, after Rende, Viteritti, Georges, arXiv:2608.12465
(re-implemented from the paper text; details not given there are our choices, marked 'ours').

psi(n) = det[ f(n)[occupied up rows, occupied down cols] ]
f_ij(n) = f0(i-j) + exp(-lam |i-j|) sum_a W_{i-j,a} y^up_{i a}(n) y^dn_{j a}(n)
  y: transformer over 2N tokens (one per site and spin), translation-equivariant ("factored" attention: weights depend
     only on (i-j, s, s'), no absolute positions). W complex (ours, needed for the flux twist), f0 static complex
     translation-invariant pairing (ours; replaces the paper's d-wave seed Delta_d, starts from a free-fermion pair function).
Hamiltonian: t = 1 (nn), t' (nnn, --tp), U; twist A per unit length along --dir on every bond (phase A * bond component),
plus fixed offsets --phx/--phy (total twist, multiples of pi; pair momentum Q = 2*offset/L is added to psi).
With --slater the pair determinant is replaced by two spin determinants of backflow plane waves (counter-check without pairing).
Optimizer: VMC_SR (MinSR / NTK form since P > M), optional momentum (SPRING-like, not used in production).
Precision: parameters, jacobian and SR in float64, forward pass in float32 (float32 parameters give NaN in MinSR).

Guide: notes/tutorial_nqs.md (method, 4x4 example, observables, pitfalls); limits of the ansatz: notes/ansatz_grenzen.md.
Usage: python nqs_sbp.py Lx Ly Nup Ndn U A tag [--tp 0] [--d 32 --layers 4 --heads 4] [--iters ..] [--init x.mpack]
  train:     nqs_sbp.py 4 4 5 5 8 0 gs --cy --iters 600 --decay 200
  twist:     nqs_sbp.py 4 4 5 5 8 0.1 tw --cy --init gs.mpack --iters 300 --decay 150 --current     (rho = J/(4 N A), Drude weight)
  evaluate:  nqs_sbp.py 4 4 5 5 8 0 ev --cy --init gs.mpack --iters 0 --neval 262144 --pair 8192 --eloc
  (network options --d/--layers/--heads/--cy/--slater must match the --init file)
Output: stdout (log, measurements), <tag>.json (energy, variance, kinetic energies, pair correlations, history; the current only in the log),
  <tag>.mpack (parameters), <tag>.ckpt (checkpoint for --resume).
Variants: nqs_sbp_qp.py (N_up = N_dn + 1, NaN protection), nqs_sbp_loc.py / nqs_sbp_joint.py (size-independent parameters, experiments).
"""
import argparse
import json
import time

import flax.linen as nn
import flax.serialization
import jax
import jax.numpy as jnp
import netket as nk
import netket.experimental as nkx
import numpy as np
import optax
from netket.operator.fermion import create as cdag, destroy as c, number as nop

import nk_patch  # noqa: F401  (chunked evaluation fix for NetKet 3.20.3 + JAX 0.8.0)

p = argparse.ArgumentParser(description="Neural quantum state (SBP transformer) for the 2D Hubbard model: training and measurements. Guide: notes/tutorial_nqs.md",
                            formatter_class=argparse.ArgumentDefaultsHelpFormatter)
p.add_argument("Lx", type=int, help="lattice size in x"); p.add_argument("Ly", type=int, help="lattice size in y")
p.add_argument("Nup", type=int, help="spin-up electrons"); p.add_argument("Ndn", type=int, help="spin-down electrons (closed shell recommended: code/shell_check.py)")
p.add_argument("U", type=float, help="Hubbard U (t = 1; negative: attractive)"); p.add_argument("A", type=float, help="twist: Peierls phase per unit length along --dir (0: none); use --cy for A != 0")
p.add_argument("tag", help="output prefix: <tag>.json / .mpack / .ckpt")

g_ = p.add_argument_group("model and boundary conditions")
g_.add_argument("--tp", type=float, default=0.0, help="t'/t, diagonal hopping"); g_.add_argument("--tpp", type=float, default=0.0, help="t''/t, (2,0)/(0,2) hopping")
g_.add_argument("--dir", default="x", help="direction of the twist A and of the measured current, x or y")
g_.add_argument("--phx", type=float, default=0.0, help="fixed total twist offset along x in radians, only multiples of pi (3.141592653589793 = antiperiodic)")
g_.add_argument("--phy", type=float, default=0.0, help="fixed total twist offset along y, as --phx")
g_.add_argument("--V", default="", help="extended Hubbard: 'V1,V2,V3,V4' (units of t) for sum_<ij> V n_i n_j on shells (1,0) / (1,1) / (2,0) / (2,1), n = n_up + n_dn (ab initio V_n, e.g. Schmid 2023)")
g_.add_argument("--mod", default="", choices=["", "T", "L"], help="static modulated vector potential at q=(0,2pi/Ly): T: A_x(y)=Am cos(qy) (transverse); L: pure gauge along y (must give dE=0). "
                "T is not usable with this translation-invariant ansatz (gives only the diamagnetic bound); transverse response: vafqmc_par.py --rho_q")
g_.add_argument("--Am", type=float, default=0.0, help="amplitude of --mod")

g_ = p.add_argument_group("ansatz")
g_.add_argument("--d", type=int, default=32, help="transformer width (features per token)"); g_.add_argument("--layers", type=int, default=4, help="transformer layers")
g_.add_argument("--heads", type=int, default=4, help="attention heads (must divide --d)")
g_.add_argument("--cy", action="store_true", help="complex backflow output y = y_re + i y_im (ours); required for a twist, otherwise the state stays frozen")
g_.add_argument("--dw", type=float, default=0.0, help="start f0 from a d-wave BCS pair function with gap Delta_0 (0: Fermi-function seed); without effect if --init supplies f0")
g_.add_argument("--slater", action="store_true", help="counter-check without pairing: psi = det[Phi_up] det[Phi_dn] * J, same transformer; "
                "Phi_im = e^{i k_m r_i} (1 + sum_a y_ia B_ma) with the N lowest free k (twist grid), log J = sum over tokens of a linear readout")
g_.add_argument("--slk", default="", help="--slater open shell: grid indices 'n,m;...' of the partially filled top shell to occupy (both spins)")
g_.add_argument("--spinproj", action="store_true", help="spin-flip projection psi(x) - (-1)^(Nup Ndn) psi(Fx) (Nup = Ndn): removes odd-S components (triplet); doubles the cost")
g_.add_argument("--mdproj", type=int, default=0, help="+1/-1: projection onto the even/odd sector of the diagonal mirror Md (x<->y), psi(x) + s sigma(x) psi(Md x); needs Lx = Ly and phx = phy (then Md is a symmetry of H in the uniform gauge); 0: off")
g_.add_argument("--init", default=None, help="start (or evaluate, with --iters 0) from this parameter file <tag>.mpack; entries missing there keep their fresh start value")
g_.add_argument("--noQ", action="store_true", help="debug: no pair momentum factor"); g_.add_argument("--nobf", action="store_true", help="debug: switch off the backflow term (f = f0)")

g_ = p.add_argument_group("training (MinSR)")
g_.add_argument("--iters", type=int, default=1000, help="training steps; 0: evaluation only"); g_.add_argument("--lr", type=float, default=0.02, help="learning rate")
g_.add_argument("--decay", type=int, default=0, help="last N iterations: lr decays geometrically to lr*decayfac; 0: constant (recommended: ~1/3 of --iters)")
g_.add_argument("--decayfac", type=float, default=0.1, help="--decay: final lr / lr")
g_.add_argument("--shift", type=float, default=1e-3, help="diagonal shift of the MinSR matrix (raise it if the training gives NaN)")
g_.add_argument("--momentum", type=float, default=0.0, help="SPRING-like momentum of the MinSR step; 0: plain MinSR (all production runs)")
g_.add_argument("--every", type=int, default=50, help="print the mean energy and write <tag>.ckpt every n iterations")
g_.add_argument("--resume", action="store_true", help="continue from <tag>.ckpt if it exists (same command line otherwise)")

g_ = p.add_argument_group("sampling")
g_.add_argument("--ns", type=int, default=4096, help="samples per training step (cost of MinSR ~ ns^2)"); g_.add_argument("--chains", type=int, default=2048, help="Markov chains")
g_.add_argument("--discard", type=int, default=1, help="sweeps discarded per chain before each new sample set"); g_.add_argument("--sweep", type=int, default=0, help="Metropolis steps per sweep; 0: number of sites")
g_.add_argument("--hopr", type=int, default=1, help="sampler hop range: 1 nn, 2 +diagonal, 3 +second neighbours along axes")

g_ = p.add_argument_group("memory and speed")
g_.add_argument("--chunk", type=int, default=1024, help="configurations per network evaluation (reduce on GPU out-of-memory)")
g_.add_argument("--chunkbwd", type=int, default=0, help="samples per chunk of the jacobian (backward pass); 0: no separate limit")
g_.add_argument("--evalpart", type=int, default=16384, help="final evaluation in parts of this many samples (GPU memory)")
g_.add_argument("--onthefly", action="store_true", help="minSR NTK on the fly (NetKet default when unset!); off: dense chunked jacobian. On the fly the jacobian of ALL samples is formed per chunk -> OOM for ns 4096 on 4x16")
g_.add_argument("--profile", action="store_true", help="time the pieces of one iteration, then exit")

g_ = p.add_argument_group("final evaluation and measurements")
g_.add_argument("--neval", type=int, default=65536, help="fresh samples of the final evaluation (only this energy counts, never the training minimum)")
g_.add_argument("--current", action="store_true", help="measure <dH/dA> (current) along --dir; rho = J/(4 N A) = Drude weight (standard estimator, better than energy differences)")
g_.add_argument("--pair", type=int, default=0, help="d-wave pair-pair correlations P_d(r) with this many samples (0: off)")
g_.add_argument("--pairr", default="", help="only these displacements, e.g. '0,4;0,8' (default: standard set)")
g_.add_argument("--pairG", type=int, default=1, help="also measure one-body G(r) for P_d-bar (1) or not (0)")
g_.add_argument("--pairpart", type=int, default=1024, help="pair expectation values in parts of this many samples (GPU memory)")
g_.add_argument("--pairchunk", type=int, default=128, help="--pair: configurations per network evaluation")
g_.add_argument("--paircheck", action="store_true", help="compare the sparse pair estimator with NetKet on the last part")
g_.add_argument("--eloc", action="store_true", help="diagnostics and structure factors: local-energy tails, density map, double occupancy, N(q), S(q)")
g_.add_argument("--symdump", type=int, default=0, help="dump this many samples with log psi(x) and log psi(g x) for g = C4, Mx, Md, spin flip (needs --init), then exit; analysis: code/nqs_sym_ana.py")

g_ = p.add_argument_group("abandoned: linear response around a state (linresp.py, phase_resp.py; captures only part of the relaxation, use --current)")
g_.add_argument("--phaseresp", action="store_true", help="variational phase linear response of the twist energy from psi0 samples (needs --init), then exit")
g_.add_argument("--prfeat", default="2", choices=["0", "2", "3"], help="--phaseresp: phase features; 0: none (frozen state), 2: doublon-holon and hole-spin-bond, 3: + further pairs and three-body")
g_.add_argument("--prR3", type=int, default=2, help="--phaseresp / --lrfeat 3: range of the three-body features")
g_.add_argument("--prchunk", type=int, default=64, help="--phaseresp/--linresp: samples per chunk"); g_.add_argument("--prdump", action="store_true", help="--phaseresp: write the features to <tag>_prdump.npz")
g_.add_argument("--linresp", action="store_true", help="linear response in the parameter space of the network (needs --init), then exit")
g_.add_argument("--lrfeat", default="", help="linresp: also pure-phase features 2/3"); g_.add_argument("--lrproj", type=int, default=0, help="projected linresp with up to this many directions")
g_.add_argument("--lrdir", default=None, help="twist energy along the direction from --init to this state (.mpack), then exit")
g_.add_argument("--lrdirA", type=float, default=0.1, help="--lrdir: twist at which that state was trained"); g_.add_argument("--lrbase", default=None, help="lrdir: direction relative to this state instead of init")
a = p.parse_args()
Lx, Ly, Ns = a.Lx, a.Ly, a.Lx * a.Ly
# uniform gauge: phase per bond = offset/L (+ A along dir). Free dispersion eps(k - a0) on the PBC k grid.
AX0, AY0 = a.phx / Lx, a.phy / Ly
AX, AY = AX0 + (a.A if a.dir == "x" else 0.0), AY0 + (a.A if a.dir == "y" else 0.0)
# pair momentum Q = 2 a0: the Fermi sea is symmetric about a0, so up k pairs with down Q - k (needs offset in pi*Z)
for ph in (a.phx, a.phy):
    assert abs(ph / np.pi - round(ph / np.pi)) < 1e-9, "offsets must be multiples of pi (pair momentum on the k grid)"
QX, QY = (0.0, 0.0) if (a.noQ or a.slater) else (2 * AX0, 2 * AY0)

g = nk.graph.Grid([Lx, Ly], pbc=True)
hi = nk.hilbert.SpinOrbitalFermions(Ns, s=1 / 2, n_fermions_per_spin=(a.Nup, a.Ndn))


def site(x, y):
    return (x % Lx) + Lx * (y % Ly)


def modphase(y, dx, dy):
    """extra Peierls phase of the bond (x,y)->(x+dx,y+dy) from --mod (q = 2pi/Ly along y)"""
    q = 2 * np.pi / Ly
    if a.mod == "T":   # A_x(y) = Am cos(q y), averaged over the two rows a diagonal bond touches
        return dx * a.Am * 0.5 * (np.cos(q * y) + np.cos(q * (y + dy)))
    if a.mod == "L":   # gradient of chi(y) = Am sin(q y) / (2 sin(q/2)): bond amplitude Am cos(q (y+1/2)) for dy=1
        chi = lambda yy: a.Am * np.sin(q * yy) / (2 * np.sin(q / 2))
        return chi(y + dy) - chi(y)
    return 0.0


def hop(bonds, A):
    """sum over sites and given bond vectors (dx, dy, t) of -t e^{i A b} c+_{r+b} c_r + h.c., b = bond component on dir"""
    K = 0.0
    for x in range(Lx):
        for y in range(Ly):
            i = site(x, y)
            for dx, dy, t in bonds:
                j = site(x + dx, y + dy); ph = np.exp(1j * (A[0] * dx + A[1] * dy + modphase(y, dx, dy)))
                for sz in (1, -1):
                    K += -t * ph * cdag(hi, j, sz) @ c(hi, i, sz) - t * np.conj(ph) * cdag(hi, i, sz) @ c(hi, j, sz)
    return K


Kx, Ky = hop([(1, 0, 1.0)], (AX, AY)), hop([(0, 1, 1.0)], (AX, AY))
H = Kx + Ky + sum(a.U * nop(hi, i, 1) @ nop(hi, i, -1) for i in range(Ns))
if a.tp != 0:
    H = H + hop([(1, 1, a.tp), (1, -1, a.tp)], (AX, AY))
if a.tpp != 0:
    H = H + hop([(2, 0, a.tpp), (0, 2, a.tpp)], (AX, AY))
VSH = [[(1, 0), (0, 1)], [(1, 1), (1, -1)], [(2, 0), (0, 2)], [(2, 1), (1, 2), (2, -1), (1, -2)]]
VN = [float(v) for v in a.V.split(",")] if a.V else []
for vn, sh in zip(VN, VSH):   # sum over sites and shell vectors of V n_i n_j (same bond convention as hop)
    if vn != 0:
        for x in range(Lx):
            for y in range(Ly):
                for dx, dy in sh:
                    i, j = site(x, y), site(x + dx, y + dy)
                    H = H + vn * (nop(hi, i, 1) + nop(hi, i, -1)) @ (nop(hi, j, 1) + nop(hi, j, -1))
H = nkx.operator.ParticleNumberAndSpinConservingFermioperator2nd.from_fermionoperator2nd(H.collect())


def hopJ(bonds, A, d):
    """dH_hop/dA along d (current operator): derivative of -t e^{i(A b)} c+_{r+b} c_r + h.c. w.r.t. the A component on d"""
    K = 0.0
    for x in range(Lx):
        for y in range(Ly):
            i = site(x, y)
            for dx, dy, t in bonds:
                b = dx if d == "x" else dy
                if b == 0:
                    continue
                j = site(x + dx, y + dy); ph = np.exp(1j * (A[0] * dx + A[1] * dy + modphase(y, dx, dy)))
                for sz in (1, -1):
                    K += -t * 1j * b * ph * cdag(hi, j, sz) @ c(hi, i, sz) + t * 1j * b * np.conj(ph) * cdag(hi, i, sz) @ c(hi, j, sz)
    return K

xy = np.array([[x, y] for y in range(Ly) for x in range(Lx)])
dv = (xy[:, None, :] - xy[None, :, :]) % np.array([Lx, Ly])
DID = dv[..., 0] + Lx * dv[..., 1]                                     # translation class of i - j
dmin = np.minimum(dv, np.array([Lx, Ly]) - dv)
DIST = np.sqrt((dmin ** 2).sum(-1)).astype(np.float32)                 # torus distance |i - j|
QR = (QX * xy[:, 0] + QY * xy[:, 1]).astype(np.float32)               # Q . r_j per site


def f0_init(key, shape):   # free-fermion-like pair function f0(r) = sum_k g(eps_k) e^{ikr}
    kx = 2 * np.pi * np.arange(Lx) / Lx; ky = 2 * np.pi * np.arange(Ly) / Ly
    K = np.array([[u, v] for v in ky for u in kx])
    cx, cy = np.cos(K[:, 0] - AX0), np.cos(K[:, 1] - AY0)
    eps = -2 * (cx + cy) - 4 * a.tp * cx * cy - 2 * a.tpp * (2 * cx ** 2 - 1 + 2 * cy ** 2 - 1)
    mu = np.sort(eps)[a.Nup - 1]; gk = 1 / (1 + np.exp((eps - mu) / 0.5))
    if a.dw > 0:   # projected d-wave BCS: phi_k = Delta_k / (xi_k + E_k), small s part avoids 0/0 on the nodes
        mu = 0.5 * (np.sort(eps)[a.Nup - 1] + np.sort(eps)[a.Nup]); xi = eps - mu
        dk = a.dw * (cx - cy) + 0.02
        gd = dk / (xi + np.sqrt(xi ** 2 + dk ** 2))
        gk = gd * np.abs(gk).max() / np.abs(gd).max()
    f = (np.exp(1j * xy @ K.T) * gk).sum(1) / Ns                        # f0 at displacement r = xy
    return (jnp.stack([jnp.asarray(f.real), jnp.asarray(f.imag)]).astype(jnp.float32) \
        + (0.0 if a.nobf else 1e-3) * jax.random.normal(key, shape, jnp.float32)).astype(jnp.float64)


def pw_orbitals(n_):   # plane waves e^{i k r} for the n_ lowest free levels eps(k - a0) (uniform gauge, PBC k grid)
    kx = 2 * np.pi * np.arange(Lx) / Lx; ky = 2 * np.pi * np.arange(Ly) / Ly
    K = np.array([[u, v] for v in ky for u in kx])
    cx, cy = np.cos(K[:, 0] - AX0), np.cos(K[:, 1] - AY0)
    eps = -2 * (cx + cy) - 4 * a.tp * cx * cy - 2 * a.tpp * (2 * cx ** 2 - 1 + 2 * cy ** 2 - 1)
    o = np.argsort(eps, kind="stable")
    if n_ < Ns and abs(eps[o[n_]] - eps[o[n_ - 1]]) < 1e-9:
        top = abs(eps - eps[o[n_ - 1]]) < 1e-9; full = list(np.nonzero(eps < eps[o[n_ - 1]] - 1e-9)[0])
        if a.slk:
            pick = [int(t.split(",")[0]) + Lx * int(t.split(",")[1]) for t in a.slk.split(";")]
            assert all(top[i] for i in pick) and len(full) + len(pick) == n_, "slk must fill the open top shell"
            o = np.array(full + pick)
        print(f"warning: open shell for {n_} particles (eps {eps[o[n_ - 1]]:.4f} degenerate), occupied top shell "
              f"{[(int(i % Lx), int(i // Lx)) for i in o[len(full):n_]]}", flush=True)
    return jnp.asarray(np.exp(1j * xy @ K[o[:n_]].T).astype(np.complex64))   # (Ns, n_)


PWU, PWD = (pw_orbitals(a.Nup), pw_orbitals(a.Ndn)) if a.slater else (None, None)


class Layer(nn.Module):
    d: int
    heads: int

    @nn.compact
    def __call__(self, x):                       # x: (B, 2N, d)
        dh = self.d // self.heads
        h = nn.LayerNorm(param_dtype=jnp.float64, dtype=jnp.float32)(x)
        v = nn.Dense(self.d, use_bias=False, param_dtype=jnp.float64, dtype=jnp.float32)(h).reshape(*h.shape[:-1], self.heads, dh)
        aw = self.param("attn", nn.initializers.normal(1.0 / Ns), (self.heads, 2, 2, Ns), jnp.float64).astype(jnp.float32)
        Afull = aw[:, :, :, DID]                                      # (H, s, s', N, N)
        Afull = Afull.transpose(0, 1, 3, 2, 4).reshape(self.heads, 2 * Ns, 2 * Ns)
        o = jnp.einsum("hst,bthc->bshc", Afull, v).reshape(*h.shape)
        x = x + nn.Dense(self.d, param_dtype=jnp.float64, dtype=jnp.float32)(o)
        h = nn.LayerNorm(param_dtype=jnp.float64, dtype=jnp.float32)(x)
        h = nn.Dense(2 * self.d, param_dtype=jnp.float64, dtype=jnp.float32)(h)
        return x + nn.Dense(self.d, param_dtype=jnp.float64, dtype=jnp.float32)(nn.gelu(h))


if a.mdproj:   # diagonal mirror (x,y) -> (y,x): site permutation g and fermion sign via inversion count (ascending site order per spin block)
    assert Lx == Ly and abs(a.phx - a.phy) < 1e-12 and a.mdproj in (1, -1), "--mdproj needs Lx = Ly, phx = phy, value +1/-1"
    MDG = np.array([(i // Lx) + Lx * (i % Lx) for i in range(Ns)])
    MDP = np.concatenate([MDG, Ns + MDG])                               # (g x)[j] = x[g(j)] (g is an involution)
    MDM = jnp.asarray(np.triu((MDG[:, None] > MDG[None, :]).astype(np.float32), 1))   # pairs i < j with g(i) > g(j)


def md_double(n):   # batch [x, Md x]
    return jnp.concatenate([n, n[:, MDP]]) if a.mdproj else n


def md_combine(out, n):   # psi_s(x) = psi(x) + s sigma(x) psi(Md x)
    if not a.mdproj:
        return out
    B2 = out.shape[0] // 2; o1, o2 = out[:B2], out[B2:]; nf = n[:B2].astype(jnp.float32)
    inv = jnp.einsum("bi,ij,bj->b", nf[:, :Ns], MDM, nf[:, :Ns]) + jnp.einsum("bi,ij,bj->b", nf[:, Ns:], MDM, nf[:, Ns:])
    sig = 1.0 - 2.0 * jnp.mod(jnp.round(inv), 2.0)
    m = jnp.maximum(o1.real, o2.real)
    return m + jnp.log(jnp.exp(o1 - m) + a.mdproj * sig * jnp.exp(o2 - m))


class SBP(nn.Module):
    d: int
    layers: int
    heads: int

    @nn.compact
    def __call__(self, n):
        shp = n.shape[:-1]
        n = n.reshape(-1, 2 * Ns)
        if a.spinproj:   # evaluate at x and at the spin-flipped x in one batch
            B = n.shape[0]
            n = jnp.concatenate([n, jnp.concatenate([n[:, Ns:], n[:, :Ns]], axis=1)])
        n = md_double(n)
        tok = jnp.concatenate([jnp.zeros(Ns, jnp.int32), jnp.ones(Ns, jnp.int32)])   # spin block of each token
        emb = self.param("emb", nn.initializers.normal(1.0), (2, 2, self.d), jnp.float64).astype(jnp.float32)           # [spin block, occupation]
        x = emb[tok[None, :], n.astype(jnp.int32)]                                    # (B, 2N, d)
        for _ in range(self.layers):
            x = Layer(self.d, self.heads)(x)
        y = nn.LayerNorm(param_dtype=jnp.float64, dtype=jnp.float32)(x); y0 = y
        if a.cy:   # imaginary part of the backflow features, starts at zero
            y = y + 1j * nn.Dense(self.d, param_dtype=jnp.float64, dtype=jnp.float32, name="y_im",
                                  kernel_init=nn.initializers.zeros)(y)
        yu, yd = y[:, :Ns], y[:, Ns:]
        if a.slater:   # no pairing: backflow plane-wave orbitals per spin + transformer Jastrow (translation covariant)
            Bu = self.param("Bu", nn.initializers.normal(1e-3), (2, a.Nup, self.d), jnp.float64).astype(jnp.float32)
            Bd = self.param("Bd", nn.initializers.normal(1e-3), (2, a.Ndn, self.d), jnp.float64).astype(jnp.float32)
            Pu = PWU[None] * (1 + jnp.einsum("bia,ma->bim", yu, Bu[0] + 1j * Bu[1]))
            Pd = PWD[None] * (1 + jnp.einsum("bia,ma->bim", yd, Bd[0] + 1j * Bd[1]))
            jo = nn.Dense(2, param_dtype=jnp.float64, dtype=jnp.float32, name="jas", kernel_init=nn.initializers.zeros)(y0)

            def one_s(pu, pd, nb):
                iu = jnp.nonzero(nb[:Ns], size=a.Nup)[0]; idn = jnp.nonzero(nb[Ns:], size=a.Ndn)[0]
                s1, l1 = jnp.linalg.slogdet(pu[iu]); s2, l2 = jnp.linalg.slogdet(pd[idn])
                return l1 + l2 + jnp.log(s1) + jnp.log(s2)
            out = jax.vmap(one_s)(Pu.astype(jnp.complex64), Pd.astype(jnp.complex64), n) + (jo[..., 0] + 1j * jo[..., 1]).sum(-1)
            out = md_combine(out, n)
            if a.spinproj:
                o1, o2 = out[:B], out[B:]; m = jnp.maximum(o1.real, o2.real); sF = (-1.0) ** (a.Nup * a.Ndn)
                out = m + jnp.log(jnp.exp(o1 - m) - sF * jnp.exp(o2 - m))
            return out.reshape(shp)
        W = self.param("W", nn.initializers.normal(1e-2 / np.sqrt(self.d)), (2, Ns, self.d), jnp.float64).astype(jnp.float32)
        Wc = (W[0] + 1j * W[1])[DID]                                    # (N, N, d) by displacement i-j
        lam = self.param("lam", nn.initializers.constant(0.5), (), jnp.float64).astype(jnp.float32)
        F0 = self.param("f0", f0_init, (2, Ns)).astype(jnp.float32)
        f0 = (F0[0] + 1j * F0[1])[DID]
        f = f0[None] + jnp.exp(-jnp.abs(lam) * DIST)[None] * jnp.einsum("ija,bia,bja->bij", Wc, yu, yd)
        if a.nobf:
            f = jnp.broadcast_to(f0[None], f.shape)

        def one(fb, nb):
            iu = jnp.nonzero(nb[:Ns], size=a.Nup)[0]; idn = jnp.nonzero(nb[Ns:], size=a.Ndn)[0]
            s, ld = jnp.linalg.slogdet(fb[iu][:, idn])
            return ld + jnp.log(s)
        out = jax.vmap(one)(f.astype(jnp.complex64), n)
        if QX != 0 or QY != 0:   # pair momentum: f_ij -> e^{i Q r_j} f_ij  =>  psi *= exp(i Q . sum of down positions)
            out = out + 1j * (n[:, Ns:].astype(jnp.float32) @ jnp.asarray(QR))
        out = md_combine(out, n)
        if a.spinproj:   # psi_P(x) = psi(x) - s psi(Fx), s = (-1)^(Nup Ndn): projector (1 - F)/2 onto even S (contains the singlet)
            o1, o2 = out[:B], out[B:]
            m = jnp.maximum(o1.real, o2.real)
            sF = (-1.0) ** (a.Nup * a.Ndn)
            out = m + jnp.log(jnp.exp(o1 - m) - sF * jnp.exp(o2 - m))
        return out.reshape(shp)


model = SBP(a.d, a.layers, a.heads)
if a.hopr > 1:   # longer hops let the chain pass doublon barriers (spin exchange at large U)
    vecs = [(1, 0), (0, 1), (1, 1), (1, -1), (2, 0), (0, 2)][: {2: 4, 3: 6}[a.hopr]]
    ed = {tuple(sorted((site(x, y), site(x + dx, y + dy)))) for x in range(Lx) for y in range(Ly) for dx, dy in vecs}
    g = nk.graph.Graph(edges=sorted(e for e in ed if e[0] != e[1]))
sa = nk.sampler.MetropolisFermionHop(hi, graph=g, n_chains=a.chains, spin_symmetric=True,
                                   sweep_size=a.sweep or Ns)
vs = nk.vqs.MCState(sa, model, n_samples=a.ns, n_discard_per_chain=a.discard, seed=1, sampler_seed=2, chunk_size=a.chunk)
if a.init:
    old = flax.serialization.msgpack_restore(open(a.init, "rb").read())
    new = flax.serialization.to_state_dict(vs.variables)

    def merge(n_, o_):   # copy matching entries; new submodules (e.g. y_im) keep their init
        return {k: (merge(v, o_[k]) if isinstance(v, dict) else o_[k]) if k in o_ else v for k, v in n_.items()}
    vs.variables = flax.serialization.from_state_dict(vs.variables, merge(new, old))
vs.sample(n_discard_per_chain=64)   # burn-in once; chains persist between iterations
print("parameters:", vs.n_parameters, flush=True)
if a.lrdir:   # E2 along (theta(lrdir) - theta(init)) / lrdirA
    import linresp
    oldd = flax.serialization.msgpack_restore(open(a.lrdir, "rb").read())["params"]
    base = vs.parameters if not a.lrbase else flax.serialization.from_state_dict(
        vs.parameters, flax.serialization.msgpack_restore(open(a.lrbase, "rb").read())["params"])
    cdir = jax.tree_util.tree_map(lambda u, v: (jnp.asarray(u) - v) / a.lrdirA, flax.serialization.from_state_dict(vs.parameters, oldd), base)
    linresp.evaldir(vs, H, a, Lx, Ly, cdir)
    raise SystemExit
if a.linresp:
    import linresp, phase_resp
    if a.lrfeat:
        linresp.LRFEAT = True; phase_resp.FEAT, phase_resp.R3 = a.lrfeat, a.prR3
    (linresp.run_proj if a.lrproj else linresp.run)(vs, H, a, Lx, Ly)
    raise SystemExit
if a.symdump:   # samples x ~ |psi|^2 with log psi at x and at the permuted occupations g x (fermion signs: nqs_sym_ana.py)
    xs = []
    while sum(len(c) for c in xs) < a.symdump:
        vs.sample()
        xs.append(np.asarray(vs.samples).reshape(-1, 2 * Ns))
    X = np.concatenate(xs)[: a.symdump]
    taus = {"C4": [site(-(i // Lx), i % Lx) for i in range(Ns)], "Mx": [site(-(i % Lx), i // Lx) for i in range(Ns)]}
    if Lx == Ly:
        taus["Md"] = [site(i // Lx, i % Lx) for i in range(Ns)]
    else:
        taus.pop("C4")
    out = {"x": X, "Lx": Lx, "Ly": Ly}
    def lpsi(Y):
        return np.concatenate([np.asarray(vs.log_value(jnp.asarray(Y[i:i + 1024]))) for i in range(0, len(Y), 1024)])
    out["lp"] = lpsi(X)
    for name, tau in taus.items():
        Y = np.zeros_like(X)
        for spin in range(2):
            Y[:, spin * Ns + np.array(tau)] = X[:, spin * Ns + np.arange(Ns)]
        out["lp_" + name] = lpsi(Y)
    if a.Nup == a.Ndn:
        out["lp_F"] = lpsi(np.concatenate([X[:, Ns:], X[:, :Ns]], axis=1))
    np.savez(a.tag + "_sym.npz", **out)
    print("symdump:", a.tag + "_sym.npz", len(X), flush=True)
    raise SystemExit
if a.phaseresp:
    import phase_resp
    phase_resp.FEAT, phase_resp.R3 = a.prfeat, a.prR3
    phase_resp.run(vs, H, a, Lx, Ly)
    raise SystemExit

if a.decay:   # constant lr, then lr * decayfac**((step - (iters - decay)) / decay) over the last `decay` steps
    lr_sched = optax.join_schedules([optax.constant_schedule(a.lr),
                                     optax.exponential_decay(a.lr, a.decay, a.decayfac, end_value=a.lr * a.decayfac)],
                                    [max(a.iters - a.decay, 0)])
else:
    lr_sched = a.lr
gs = nk.driver.VMC_SR(H, nk.optimizer.Sgd(learning_rate=lr_sched), diag_shift=a.shift, variational_state=vs,
                      use_ntk=True, mode="complex", momentum=a.momentum if a.momentum > 0 else None,
                      chunk_size_bwd=a.chunkbwd or None, on_the_fly=bool(a.onthefly))
log = nk.logging.RuntimeLog()
if a.profile:   # time the pieces of one iteration, then exit
    def tm(lab, f, k=3):
        f(); t = time.time()
        for _ in range(k):
            r = f()
        jax.block_until_ready(jax.tree_util.tree_leaves(r)) if r is not None else None
        print(f"{lab}: {(time.time() - t) / k:.2f}s", flush=True)
    tm("sample", lambda: vs.sample())
    tm("logpsi 1 batch", lambda: vs.log_value(vs.samples.reshape(-1, 2 * Ns)))
    tm("expect H", lambda: vs.expect(H).mean)
    tm("full step", lambda: gs.run(n_iter=1, out=None, show_progress=False))
    raise SystemExit
t0 = time.time()
import os, pickle
ck = a.tag + ".ckpt"; start = 0; hist0 = []
if a.resume and os.path.exists(ck):   # parameters, optimizer state (lr-schedule count), SPRING momentum, history
    ckd = pickle.load(open(ck, "rb"))   # (not 'c': that is the fermion destroy operator used by hopJ)
    vs.variables = jax.tree_util.tree_map(jnp.asarray, ckd["variables"])
    gs._optimizer_state = jax.tree_util.tree_map(jnp.asarray, ckd["opt"])
    if ckd["old"] is not None:
        gs._old_updates = jax.tree_util.tree_map(jnp.asarray, ckd["old"])
    gs._step_count = start = ckd["step"]; hist0 = ckd["hist"]
    vs.sample(n_discard_per_chain=64)
    print(f"resumed from {ck} at it {start}", flush=True)
for blk in range(start, a.iters, a.every):   # progress every a.every steps
    gs.run(n_iter=min(a.every, a.iters - blk), out=log, show_progress=False)
    e = np.asarray(log.data["Energy"]["Mean"].real)
    print(f"it {blk + a.every}: E={e[-a.every:].mean():.5f} min={np.nanmin(e[-a.every:]):.5f} "
          f"nan={int(np.isnan(e).sum())} ({time.time() - t0:.0f}s)", flush=True)
    g = lambda t: jax.tree_util.tree_map(np.asarray, jax.device_get(t))
    pickle.dump(dict(variables=g(vs.variables), opt=g(gs._optimizer_state), step=gs.step_count,
                     old=None if getattr(gs, "_old_updates", None) is None else g(gs._old_updates),
                     hist=hist0 + e.tolist()), open(ck + ".tmp", "wb"))
    os.replace(ck + ".tmp", ck)
hist = hist0 + (np.asarray(log.data["Energy"]["Mean"].real).tolist() if "Energy" in log.data else [])

if a.iters:   # save the trained state before the (memory-hungry) final evaluation
    open(a.tag + ".mpack", "wb").write(flax.serialization.to_bytes(vs.variables))
# final evaluation in independent parts (the full-size evaluation ran out of GPU memory with t', t'')
KxC, KyC = (nkx.operator.ParticleNumberAndSpinConservingFermioperator2nd.from_fermionoperator2nd(K_.collect()) for K_ in (Kx, Ky))   # fast form (was generic FermionOperator2nd)
npart = max(1, a.neval // a.evalpart); vs.n_samples = min(a.neval, a.evalpart); parts = []
for _ in range(npart):
    vs.reset(); parts.append((vs.expect(H), vs.expect(KxC), vs.expect(KyC)))
    if a.current:   # <dH/dA> on the same samples (Hellmann-Feynman slope; adiabatic E = E0 + 2 N rho A^2 -> J = 4 N rho A)
        if _ == 0:
            bl = [(1, 0, 1.0), (0, 1, 1.0)] + ([(1, 1, a.tp), (1, -1, a.tp)] if a.tp else []) + ([(2, 0, a.tpp), (0, 2, a.tpp)] if a.tpp else [])
            JC = nkx.operator.ParticleNumberAndSpinConservingFermioperator2nd.from_fermionoperator2nd(hopJ(bl, (AX, AY), a.dir).collect())
            jparts = []
        jparts.append(vs.expect(JC))
if a.current:
    J = np.mean([complex(x.mean) for x in jparts]); dJ = np.sqrt(np.sum([float(x.error_of_mean) ** 2 for x in jparts])) / len(jparts)
    print(f"current <dH/dA_{a.dir}> = {J.real:.5f} {J.imag:+.5f}j +- {dJ:.5f};  rho_slope = J/(4 N A) = "
          + (f"{J.real / (4 * Ns * a.A):.4f} +- {dJ / (4 * Ns * a.A):.4f}" if a.A else "n/a (A=0)"), flush=True)


class _S:   # combined statistics of independent parts
    def __init__(self, st):
        self.mean = np.mean([complex(x.mean) for x in st])
        self.error_of_mean = np.sqrt(np.sum([float(x.error_of_mean) ** 2 for x in st])) / len(st)
        self.variance = np.mean([float(x.variance) for x in st]); self.R_hat = max(float(x.R_hat) for x in st)


E, ekx, eky = (_S([p_[k] for p_ in parts]) for k in range(3))
res = dict(model="slater" if a.slater else "sbp", d=a.d, layers=a.layers, heads=a.heads, P=int(vs.n_parameters), dir=a.dir, tp=a.tp, tpp=a.tpp, phx=a.phx, phy=a.phy, dw=a.dw,
           Lx=Lx, Ly=Ly, Nup=a.Nup, Ndn=a.Ndn, U=a.U, V=a.V, mdproj=a.mdproj, A=a.A, iters=a.iters, ns=a.ns,
           E=float(E.mean.real), dE=float(E.error_of_mean), varE=float(E.variance),
           kin_x=-float(ekx.mean.real) / Ns, kin_y=-float(eky.mean.real) / Ns,
           R_hat=float(E.R_hat), mod=a.mod, Am=a.Am, time=time.time() - t0, hist=hist[::5], neval_parts=npart)
print(json.dumps({k: v for k, v in res.items() if k != "hist"}))
if a.eloc:   # (on the last evaluation part only) heavy tails of E_loc make varE (and the error bar) unreliable; density shows stripes
    el = np.asarray(vs.local_estimators(H)).real.ravel()
    q = np.quantile(el, [1e-4, 1e-3, 0.01, 0.5, 0.99, 0.999, 1 - 1e-4])
    print("Eloc quantiles 1e-4..1-1e-4:", np.round(q, 3).tolist())
    for cc in (5, 10, 20):
        m = np.abs(el - np.median(el)) < cc * np.std(el[np.abs(el - np.median(el)) < np.quantile(np.abs(el - np.median(el)), 0.99)])
        print(f"clip {cc}sig: drop {int((~m).sum())}  mean={el[m].mean():.5f} var={el[m].var():.4f}")
    print("acceptance:", float(vs.sampler_state.acceptance))
    nb = 16; mom = el.reshape(nb, -1).mean(1); print(f"block means: {mom.mean():.5f} +- {mom.std() / np.sqrt(nb - 1):.5f}")
    sm = np.asarray(vs.samples).reshape(-1, 2 * Ns); nu, nd = sm[:, :Ns], sm[:, Ns:]
    print("double occ per site:", float((nu * nd).mean()))
    dens = np.zeros((Ly, Lx)); dens[xy[:, 1], xy[:, 0]] = (nu + nd).mean(0)
    print("density (rows y, cols x):"); print(np.round(dens, 3))
    sz = np.zeros((Ly, Lx)); sz[xy[:, 1], xy[:, 0]] = 0.5 * (nu - nd).mean(0); print("Sz:", np.round(sz, 3).ravel().tolist())
    ng = np.zeros((len(sm), Ly, Lx)); ng[:, xy[:, 1], xy[:, 0]] = nu + nd; nbar = ng.mean()
    print("charge corr along y <n(y)n(y+d)>-n^2:", [round(float((ng * np.roll(ng, -d, 1)).mean() - nbar ** 2), 4) for d in range(Ly)])
    sg = np.zeros((len(sm), Ly, Lx)); sg[:, xy[:, 1], xy[:, 0]] = 0.5 * (nu - nd)
    print("stag spin corr along y 4<Sz Sz>(-1)^d:", [round(float(4 * (sg * np.roll(sg, -d, 1)).mean() * (-1) ** d), 4) for d in range(Ly)])
    # charge structure factor N(q) = <|sum_i dn_i e^{i q r_i}|^2> / Ns for q along y (q_x = 0) and along x (q_y = 0), errors from nb
    # chain blocks. On the torus the density itself is uniform (translation invariance): stripes show up only here (peak at 2pi/lambda).
    dn = (nu + nd).astype(float); dn -= dn.mean()
    for ax_, L_, col in (("y", Ly, 1), ("x", Lx, 0)):
        ks = np.arange(1, L_ // 2 + 1); ph = np.exp(2j * np.pi * np.outer(ks, xy[:, col]) / L_)
        Sq = np.abs(dn @ ph.T) ** 2 / Ns; bm = Sq[: len(Sq) // nb * nb].reshape(nb, -1, len(ks)).mean(1)
        print(f"N(q) along {ax_}, q = 2pi k/{L_}, k = 1..{L_ // 2}: "
              + "  ".join(f"{m_:.4f}({e_:.4f})" for m_, e_ in zip(bm.mean(0), bm.std(0) / np.sqrt(nb - 1))), flush=True)
    # full 2D structure factors on the q grid (2pi kx/Lx, 2pi ky/Ly): charge N(q) and spin S(q) = 4/Ns <|sum Sz e^{iqr}|^2>
    # (4 Sz^2 normalisation: S(q) = 1 per site for uncorrelated moments). Stripes: N peak at q != 0, S peak shifted from (pi,pi).
    qx, qy = np.meshgrid(np.arange(Lx), np.arange(Ly), indexing="ij"); qx, qy = qx.ravel(), qy.ravel()
    ph2 = np.exp(2j * np.pi * (np.outer(qx, xy[:, 0]) / Lx + np.outer(qy, xy[:, 1]) / Ly))
    for lab_, f_ in (("N", dn), ("S", (nu - nd).astype(float))):
        Q = np.abs(f_ @ ph2.T) ** 2 / Ns; bq = Q[: len(Q) // nb * nb].reshape(nb, -1, len(qx)).mean(1)
        m_, e_ = bq.mean(0), bq.std(0) / np.sqrt(nb - 1)
        print(f"{lab_}(q) 2D, rows kx = 0..{Lx - 1}, cols ky = 0..{Ly - 1} (q = 2pi k/L):"); print(np.round(m_.reshape(Lx, Ly), 3))
        top = np.argsort(-m_)[:6]
        print(f"{lab_}(q) top: " + "  ".join(f"({qx[i]},{qy[i]}) {m_[i]:.3f}({e_[i]:.3f})" for i in top), flush=True)
if a.pair:   # P_d(r) = (1/Lx) sum_{i in row 0} <D+_i D_{i+r}>, D+_i = 1/2 sum_delta s_delta b+_{i,i+delta}, singlet b+ on a bond
    # uniform gauge: b+_{ij} carries the Wilson factor e^{i(AX(x_i+x_j) + AY(y_i+y_j))} (unwrapped coordinates),
    # so that P_d is gauge covariant (real for a real state in the boundary gauge); without it APBC values are mixed.
    def bdag(i, j, w=1.0):
        return (cdag(hi, i, 1) @ cdag(hi, j, -1) - cdag(hi, i, -1) @ cdag(hi, j, 1)) * (w / np.sqrt(2))

    def bop(i, j, w=1.0):
        return (c(hi, j, -1) @ c(hi, i, 1) - c(hi, j, 1) @ c(hi, i, -1)) * (np.conj(w) / np.sqrt(2))
    nbr = [(1, 0, 1), (-1, 0, 1), (0, 1, -1), (0, -1, -1)]

    def Dd(x, y, dag):
        i = site(x, y)
        return sum(0.5 * s_ * (bdag if dag else bop)(i, site(x + dx, y + dy),
                   np.exp(1j * (AX0 * (2 * x + dx) + AY0 * (2 * y + dy)))) for dx, dy, s_ in nbr)
    vs.n_samples = min(a.pair, a.pairpart); vs.chunk_size = a.pairchunk; pres = {}   # reference sites: row y=0 (ansatz ~translation invariant)
    # v11 sparse estimator: NetKet pads these operators to ~1e4 connections per sample (4x16) of which ~15 are nonzero, and
    # vs.expect evaluates the network on all of them (~1 h per displacement). Here: one common sample set (parts of pairpart,
    # one sample per chain each -> rows = chains), connections built in small blocks, log psi evaluated only where mel != 0.
    SS, LS = [], []
    for _ in range(max(1, a.pair // a.pairpart)):
        vs.reset(); s_ = np.asarray(vs.samples).reshape(-1, 2 * Ns); SS.append(s_); LS.append(np.asarray(vs.log_value(jnp.asarray(s_))))
    SS, LS = np.stack(SS, 1), np.stack(LS, 1)   # (rows, parts, 2Ns), (rows, parts)
    flat, lflat = SS.reshape(-1, 2 * Ns), LS.reshape(-1)

    def sparse_expect(op, sub=32, B=4096, check=False):   # connections in blocks of sub samples on the operator's device
        xs, ws, idx = [], [], []
        for k in range(0, len(flat), sub):
            xp, mel = op.get_conn_padded(jnp.asarray(flat[k:k + sub])); xp, mel = np.asarray(xp), np.asarray(mel)
            si, ci = np.nonzero(np.abs(mel) > 1e-14); xs.append(xp[si, ci]); ws.append(mel[si, ci]); idx.append(si + k)
        xs, ws, idx = np.concatenate(xs), np.concatenate(ws), np.concatenate(idx); lv = np.zeros(len(xs), complex)
        for k in range(0, len(xs), B):   # fixed block size -> one compilation
            blk = xs[k:k + B]; n_ = len(blk)
            if n_ < B:
                blk = np.concatenate([blk, np.repeat(blk[:1], B - n_, 0)])
            lv[k:k + n_] = np.asarray(vs.log_value(jnp.asarray(blk)))[:n_]
        loc = np.zeros(len(flat), complex); np.add.at(loc, idx, ws * np.exp(lv - lflat[idx]))
        if check:   # exact comparison with NetKet's local estimator on the last part (= current vs.samples)
            ref = np.asarray(vs.local_estimators(op)).reshape(-1); mine = loc.reshape(SS.shape[:2])[:, -1]
            print(f"paircheck: max |loc_sparse - loc_netket| = {np.abs(mine - ref).max():.2e}  (scale {np.abs(ref).max():.2e}),"
                  f" nonzero conns per sample {len(xs) / len(flat):.1f}", flush=True)
        return nk.stats.statistics(jnp.asarray(loc.reshape(SS.shape[:2])))
    sets = [("y", [(0, d) for d in range(2, Ly // 2 + 1)]), ("x", [(d, 0) for d in range(2, Lx // 2 + 1)]),
            ("xy", [(2, 2)] if Ly > 2 else [])]
    if a.pairr:
        sets = [("sel", [tuple(int(v) for v in t.split(",")) for t in a.pairr.split(";") if t])]
    for lab, rr in sets:
        for rx, ry in rr:
            op = sum(Dd(x, 0, True) @ Dd(x + rx, ry, False) for x in range(Lx)) * (1.0 / Lx)
            op = nkx.operator.ParticleNumberAndSpinConservingFermioperator2nd.from_fermionoperator2nd(op.collect())
            ex = sparse_expect(op, check=a.paircheck and not pres); pres[f"{rx},{ry}"] = [complex(ex.mean).real, complex(ex.mean).imag, float(ex.error_of_mean)]
            print(f"P_d({rx},{ry}) = {complex(ex.mean):.5f} +- {float(ex.error_of_mean):.5f}", flush=True)
    # one-body G(r) = <c+_0 c_r> (uniform gauge, spin averaged, row-0 references) -> uncorrelated P_d-bar for the vertex part
    gr = np.zeros((Lx, Ly), complex)
    for rx in (range(Lx) if a.pairG else []):
        for ry in range(Ly):
            op = sum(cdag(hi, site(x, 0), sz) @ c(hi, site(x + rx, ry), sz) for x in range(Lx) for sz in (1, -1)) * (0.5 / Lx)
            op = nkx.operator.ParticleNumberAndSpinConservingFermioperator2nd.from_fermionoperator2nd(op.collect())
            gr[rx, ry] = complex(sparse_expect(op).mean)
    if a.pairG:
        res["G"] = [gr.real.tolist(), gr.imag.tolist()]
    print("G(r) real:", np.round(gr.real, 4).tolist(), flush=True)
    res["pair"] = pres
json.dump(res, open(a.tag + ".json", "w"))
open(a.tag + ".mpack", "wb").write(flax.serialization.to_bytes(vs.variables))
