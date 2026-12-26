"""VAFQMC driver for the 2D Hubbard model: training (SR) and evaluation, on one GPU (or several JAX devices, chains sharded).
Application guide: notes/tutorial_vafqmc.md (workflow, examples, pitfalls); this header lists the structure and option groups.

Ansatz (one of):
  default            Gaussian-HS ansatz with dense parameters (vafqmc.py), mostly historical
  --mf n             Sorella's few-parameter ansatz, canonical Slater state (vafqmc_mf.py); + --stripe P for stripe profiles
  --nambu --mf n     BCS (Nambu) state (vafqmc_nambu.py); + --nproj Nq --n0 N0 number projection (use Nq 16 at U 8),
                     --psample (sample |w_proj|, --kdelay, --cchunk), --mu_center g (propagator-mu gauge centring),
                     --tsx/--tsy (twist theta = 2 pi ts, uniform gauge), --wind (pair winding), --stripe P
Iteration: nsub x (Metropolis sweep over the Ising fields -> per-sample E_L, phase s, reweighting rw), accumulate
  A = sum Re(E_L s) rw, B = sum Re(s) rw and gradients; E = A/B, g = (gA - E gB)/B; SR: S = <O O^T> - <O><O>^T,
  delta = (S + eps tr(S)/P I)^-1 g (float64), clipped by --maxstep and --kl; fused gradient (vafqmc_fast.py) where possible.
  Parameters are averaged over the last --navg iterations; --freeze / --set fix or set single entries (e.g. alpha0:4).
Evaluation (--iters 0 --init run.pkl --neval M): energy (and <H> at N0 if projected) with jackknife error and <s>;
  --pair: d-wave P_d(r), for Nambu also G(r) and the vertex part P_d - P_d[GG]; --corr: S(q), N(q) (canonical only);
  --rho_a: stiffness d<J>/dA at fixed parameters (x and y, around the base twist), --rho_q m: transverse modes, --rho_q_only;
  --phase: sample |<U^+ e^{i phi N} U>| and reweight (against outliers from weights ~ 0 at PBC/APBC boundaries, no extra cost; preferred to --flipavg: one-flip partner),
  --sectors K: unprojected and fixed-N results from the same samples;
  --pair_s, --h2: s-wave pairs, energy variance.
Precision: --f32 propagation with full-precision matmuls, parameters/gradient/SR float64. Memory: --chunk (estimators).
Output: <tag>.out (log), <tag>.json (results, history), <tag>.pkl (parameters, input for --init).
"""
import collections
import os, sys
_nd = int(sys.argv[sys.argv.index("--ndev") + 1]) if "--ndev" in sys.argv else 16
os.environ["XLA_FLAGS"] = os.environ.get("XLA_FLAGS", "") + f" --xla_force_host_platform_device_count={_nd}"
os.environ.setdefault("JAX_PLATFORMS", "cpu")   # GPU: JAX_PLATFORMS=cuda, --ndev 1
if "--f32" in sys.argv or "--nambu" in sys.argv: os.environ.setdefault("VAFQMC_QR", "2")   # QR every 2 layers; without it float32 gives wrong Nambu results silently (<N> 9.98 instead of 10, E off by 1 %)
if "--f32" in sys.argv: os.environ.setdefault("JAX_DEFAULT_MATMUL_PRECISION", "highest")   # no TF32 products
import argparse, json, time, pickle
import optax
import numpy as np
import jax, jax.numpy as jnp
from jax import lax
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
from jax.flatten_util import ravel_pytree
jax.config.update("jax_enable_x64", True)
import vafqmc
from vafqmc import hopping, init_params, make_funcs, stats
from vafqmc_ising import make_sweep


def main():
    ap = argparse.ArgumentParser(description="VAFQMC training/evaluation for the 2D Hubbard model (see module header and notes/tutorial_vafqmc.md)",
                                 formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    ap.add_argument("Lx", type=int, help="lattice size in x"); ap.add_argument("Ly", type=int, help="lattice size in y")
    ap.add_argument("Nup", type=int, help="spin-up electrons (Nambu: Nup + Ndn = start particle number of the builder)")
    ap.add_argument("Ndn", type=int, help="spin-down electrons"); ap.add_argument("U", type=float, help="Hubbard U (t = 1)")
    ap.add_argument("tag", help="output prefix: <tag>.out/.json/.pkl")

    g = ap.add_argument_group("model and boundary conditions")
    g.add_argument("--tp", type=float, default=0.0, help="t'/t"); g.add_argument("--tpp", type=float, default=0.0, help="t''/t")
    g.add_argument("--apbcx", action="store_true", help="antiperiodic in x")
    g.add_argument("--apbcy", action="store_true", help="antiperiodic in y (canonical and default ansatz; not with --nambu)")
    g.add_argument("--A", type=float, default=0.0, help="canonical: Peierls twist per bond in --twist_dir, used in training and evaluation; "
                   "eval then prints <J> = <dH/dA> and rho_slope = J/(4 N A). Nambu: twist in x, prefer --tsx")
    g.add_argument("--twist_dir", default="x", help="direction of --A and of the measured current (x or y; canonical only)")

    g = ap.add_argument_group("ansatz (canonical)")
    g.add_argument("--mf", type=int, default=0, help="Sorella few-parameter ansatz with this many HS layers (vafqmc_mf.py); 0: dense default ansatz")
    g.add_argument("--L", type=int, default=4, help="default ansatz: number of HS layers (with --mf set to n)")
    g.add_argument("--tau", type=float, default=1.0, help="total imaginary time of the propagator (start value; time steps tau/n)")
    g.add_argument("--af", type=float, default=0.0, help="start staggered field: default ansatz phi0; --mf propagator D_AF (alpha:3); with --stripe the amplitude of the H_MF spin profile sm")
    g.add_argument("--af0", type=float, default=0.3, help="--mf: staggered field of phi_MF (start; D_AF0); if --phi_gap rejects every step, try 0")
    g.add_argument("--af_off", action="store_true", help="--mf: no AF fields at all (spin-symmetric paramagnetic ansatz)")
    g.add_argument("--phifree", action="store_true", help="--mf: phi_MF free (open shells)")
    g.add_argument("--phibreak", type=float, default=1e-4, help="--mf: fixed random on-site field in H0 (lifts shell degeneracy)")
    g.add_argument("--stripe", type=int, default=0, help="--mf (also --nambu): stripe mean field with spin period P (charge period P/2), site-dependent AF field and potential")
    g.add_argument("--stripe_dir", default="x", help="--stripe: modulation direction x or y")
    g.add_argument("--stripe_m0", type=float, default=0.5, help="--stripe: start amplitude of the phi_MF spin profile, sm0_c = m0 sin(2 pi c/P)")
    g.add_argument("--stripe_v0", type=float, default=0.5, help="--stripe: start amplitude of the phi_MF charge potential, sv0_c = v0 cos(4 pi c/P)")
    g.add_argument("--init", default=None, help="start (or evaluate) from this parameter file <tag>.pkl")
    g.add_argument("--set", default="", help="set parameter entries after init, e.g. alpha0:4=0.1,alpha:5=0")
    g.add_argument("--freeze", default="", help="keep single parameter entries fixed, e.g. alpha0:4,alpha:5 (key:index, or key for the whole leaf)")
    g.add_argument("--freeze_phi", action="store_true", help="--mf: keep the phi_MF parameters (alpha0, sm0, sv0) fixed")

    g = ap.add_argument_group("BCS (Nambu) state, number projection, twist")
    g.add_argument("--nambu", action="store_true", help="BCS (Nambu) state, grand canonical; needs --mf n; minimises <H - mu N>")
    g.add_argument("--mu", type=float, default=0.0, help="--nambu: physical chemical potential")
    g.add_argument("--dd0", type=float, default=0.1, help="--nambu: start d-wave gap of the BCS state")
    g.add_argument("--mu0", type=float, default=0.0, help="--nambu: start mean-field chemical potential of the BCS state")
    g.add_argument("--n_target", type=float, default=0.0, help="--nambu: target <N>; the physical mu follows mu += mu_gain (n_target - <N>) after every iteration (fused path)")
    g.add_argument("--mu_gain", type=float, default=0.01, help="--n_target: feedback gain")
    g.add_argument("--nproj", type=int, default=0, help="--nambu: number projection onto --n0 with this many phase points Nq (projects onto N0 mod 2Nq; Nq 16 at U = 8); objective <H> at N0")
    g.add_argument("--n0", type=int, default=0, help="--nproj: target particle number (even)")
    g.add_argument("--psample", action="store_true", help="--nproj: sample with the projected |w_proj| (vafqmc_nambu.make_sweep_proj, ~Nq x cost per sweep) instead of reweighting from |w_unproj|")
    g.add_argument("--kdelay", type=int, default=12, help="--psample: delayed updates (Green's function buffers of width 2K, flush every K sites; K ~ sqrt(N)); 0: plain Woodbury")
    g.add_argument("--cchunk", type=int, default=32, help="--psample: chains per chunk in the projected sweep (memory)")
    g.add_argument("--mu_center", type=float, default=0.0, help="--nproj: gauge centering: the propagator mu (alpha:4, frozen in SR) follows mu -= gain (Nbar_unproj - N0) after every iteration "
                   "(and every 5 burn-in sweeps), so that U(x)|BCS> stays centered at N0 (exact gauge without propagator pairing; keeps <s> up and allows small Nq); "
                   "0: off. Use it in evaluations too (typ. 0.1)")
    g.add_argument("--tsx", type=float, default=0.0, help="--nambu: twist theta_x = 2 pi tsx (tsx in [-0.5, 0.5)), uniform gauge; pair winding round(2 tsx)")
    g.add_argument("--tsy", type=float, default=0.0, help="--nambu: twist theta_y = 2 pi tsy")
    g.add_argument("--wind", default="", help="--nambu twist: force the pair winding 'nx,ny' (default round(2 ts): lowest supercurrent branch)")

    g = ap.add_argument_group("sampling and devices")
    g.add_argument("--ndev", type=int, default=16, help="CPU: number of virtual XLA host devices (chains sharded); on GPU (JAX_PLATFORMS=cuda) use 1")
    g.add_argument("--chains", type=int, default=4096, help="Markov chains in total (split over the devices)")
    g.add_argument("--chunk", type=int, default=256, help="chains per vmap chunk in the estimators (memory)")
    g.add_argument("--nsub", type=int, default=8, help="sweeps (sample batches) per iteration")
    g.add_argument("--nsub_max", type=int, default=0, help=">nsub: adapt batches per iteration to the sign, nsub_it = nsub (s_1/s_prev)^2 up to nsub_max")
    g.add_argument("--sweeps", type=int, default=1, help="sweeps between batches")
    g.add_argument("--burn", type=int, default=100, help="burn-in sweeps at the start (before training or evaluation)")
    g.add_argument("--jfield", type=int, default=0, help="--mf: positive weight exp(K sum_<ij> x_i x_j) of the Ising fields, K per layer (new parameters K:0..): 1: nearest neighbours, "
                   "2: + diagonal; correlated fields, may raise <s> at equal energy; taken from --init if the file has K (not with --psample)")
    g.add_argument("--seed", type=int, default=0, help="random seed (fields, init noise, --phibreak)")
    g.add_argument("--f32", action="store_true", help="propagation/sweep/E_L in float32 (parameters, gradient, optimiser float64)")

    g = ap.add_argument_group("optimisation")
    g.add_argument("--iters", type=int, default=0, help="optimisation iterations; 0: evaluation only (with --init, --neval)")
    g.add_argument("--lr", type=float, default=0.05, help="learning rate (SR step factor)")
    g.add_argument("--decay", type=float, default=0.0, help="lr_it = lr / (1 + it/decay); 0: constant")
    g.add_argument("--sr_eps", type=float, default=1e-2, help="SR regularisation: S + eps tr(S)/P I (or --diagshift)")
    g.add_argument("--diagshift", action="store_true", help="regularise S + eps diag(S) (Sorella) instead of eps tr(S)/P I")
    g.add_argument("--maxstep", type=float, default=0.5, help="clip the norm of the parameter step lr*delta to this")
    g.add_argument("--kl", type=float, default=0.0, help="trust region in the SR metric: lr^2 d^T S d <= kl (0: off)")
    g.add_argument("--kl_decay", action="store_true", help="shrink the KL trust region with the lr decay: kl_it = kl (lr_it/lr)^2")
    g.add_argument("--navg", type=int, default=0, help="average the parameters over the last navg iterations (Sorella: ~50)")
    g.add_argument("--adam", action="store_true", help="Adam (lr) instead of SR")
    g.add_argument("--sign_target", type=float, default=0.0, help="penalty lam*relu(target - <s>)^2 (hafqmc); 0: off")
    g.add_argument("--sign_lam", type=float, default=10.0, help="--sign_target: penalty weight lam")
    g.add_argument("--every", type=int, default=5, help="log the energy and save <tag>.pkl every n iterations")
    g.add_argument("--phi_guard", type=float, default=0.0, help="twist (--mf): reject a step if the adiabatic phi_MF selection overlap drops below this (e.g. 0.95) or stops being the lowest orbitals")
    g.add_argument("--phi_gap", type=float, default=0.0, help="--mf: reject a step if the phi_MF level gap at the Fermi level drops below this (level crossing -> d phi/d theta ~ 1/gap blows up)")
    g.add_argument("--phi_occ", action="store_true", help="reject steps that change the occupied phi subspace (overlap old/new < m - 0.5): catches steps jumping over a level crossing")

    g = ap.add_argument_group("evaluation (with --iters 0 --init run.pkl)")
    g.add_argument("--neval", type=int, default=0, help="number of sample batches (chains each) in the final evaluation; jackknife errors over chain blocks")
    g.add_argument("--pair", action="store_true", help="d-wave pair correlations P_d(r) (--chains must be a multiple of 32: jackknife blocks), r = (0,2..Ly/2), (2..Lx/2,0), (2,2), co-moving with the pair winding at a twist; "
                   "Nambu also G(r) and the vertex part P_d - P_d[GG] (plateau 4 Delta_d^2); canonical: A = 0 only")
    g.add_argument("--pair_s", action="store_true", help="--nambu: on-site (s-wave) pair correlations <Delta^2> and P(r) (conventions arXiv:2610.06319)")
    g.add_argument("--corr", action="store_true", help="charge/spin structure factors N(q), S(q) and n_i, Sz_i (canonical only)")
    g.add_argument("--h2", action="store_true", help="energy variance <H^2> - <H>^2 (Wick, canonical only); per-sample data -> tag_h2.npz")
    g.add_argument("--rho_a", action="store_true", help="--mf: stiffness d<J>/dA at fixed parameters in x and y (vafqmc_rho.py), around A = 0 or the Nambu base twist "
                   "--tsx/--tsy (incl. the persistent-current term); local curvature = upper bound for D_s, not the superfluid weight")
    g.add_argument("--rho_q", default="", help="with --rho_a: transverse modes m (comma list), A_dir(r_perp) = A cos(2 pi m r_perp/L_perp) -> rho_T(q); m=0 is the uniform rho_a")
    g.add_argument("--rho_dir", default="xy", choices=["xy", "x", "y"], help="with --rho_a: measure only this current direction (saves time on elongated cells)")
    g.add_argument("--flipavg", action="store_true", help="evaluation: average every sample with a partner that differs by one random field flip, weights |w|/(|w| + |w'|). Same expectation value, "
                   "but a sample with w ~ 0 (estimators ~ 1/w, heavy tails) no longer gives an outlier; doubles the measuring time. E, <N>, --rho_a only")
    g.add_argument("--phase", type=float, default=0.0, help="evaluation, --nambu: sample |<U^+ e^{i phi N} U>| instead of |<U^+ U>| (phi about 0.3) and reweight. Exact; the sampled weight stays finite where the "
                   "real weight at PBC/APBC boundaries is zero: such configurations are visited more often and count less, no outliers. No extra cost")
    g.add_argument("--allflip", action="store_true", help="evaluation: measure on configurations with one randomly chosen field flipped, reweighted with w / pi, pi(x) = |w(x)| + sum of |w| over all one-flip neighbours "
                   "(vafqmc_ising.make_logdens_allflip): no heavy tails from zeros of the weight, also for the field derivatives of --rho_a / --rho_fac. Exact, sampling unchanged; canonical and Nambu states, not with --flipavg, --phase, --psample")
    g.add_argument("--dump", action="store_true", help="evaluation: write the single measurements (weights, E_L, N_L, --rho_a) to <tag>_smp.npz")
    g.add_argument("--sectors", type=int, default=0, help="with --rho_a, unprojected runs: additionally E and stiffness at fixed N = n0 - 2K ... n0 + 2K from the same samples "
                   "(needs --n0; 16 phase points per measurement, slower); 0: only the fast unprojected measurement")
    g.add_argument("--rho_fac", action="store_true", help="with --rho_a, canonical states at A = 0 or unprojected Nambu states at PBC/APBC twists (0, -0.5), uniform mode: additionally the energy curvature and the stiffness for the best common factor on the field that "
                   "the state sees (vafqmc_rho.make_rho_factor); one more derivative, no training")
    g.add_argument("--rho_fac2", action="store_true", help="like --rho_fac with two factors: field early / late in the projection (make_rho_factors in vafqmc_rho.py, make_rho_factors_n in vafqmc_nambu.py); implies --rho_fac, about 3 x its measuring time; evaluation fac2_ana.py")
    g.add_argument("--mu_e", type=float, default=1.7, help="--rho_fac / --rho_fac2 of unprojected Nambu states: dE/dN (the energy that is minimised is H - mu_e N); 1.7 for U 8, doping 1/8")
    g.add_argument("--rho_q_only", action="store_true", help="with --rho_a --rho_q: skip the uniform mode m=0 (transverse modes only)")
    a = ap.parse_args(); a.rho_fac = a.rho_fac or a.rho_fac2

    devs = jax.devices(); nd = len(devs)
    assert a.chains % (nd * a.chunk) == 0 or a.chains // nd <= a.chunk, "chains must split into devices x chunks"
    mesh = Mesh(np.array(devs), ("d",)); shard = NamedSharding(mesh, P("d"))
    tw = {"A": a.A} if a.twist_dir == "x" else {"Ay": a.A, "ddir": "y"}
    TW = (2 * np.pi * a.tsx / a.Lx, 2 * np.pi * a.tsy / a.Ly); WIND = (int(np.round(2 * a.tsx)), int(np.round(2 * a.tsy)))
    if a.wind: WIND = tuple(int(t) for t in a.wind.split(","))
    assert not (a.nambu and a.apbcy), "--apbcy is not implemented for --nambu (the Nambu builder is periodic in y); use a y twist (--tsy) instead"
    if a.tsx or a.tsy or a.wind:
        assert a.nambu and not a.A and not a.apbcy and -0.5 <= a.tsx < 0.5 and -0.5 <= a.tsy < 0.5, "--tsx/--tsy: Nambu only, no --A/--apbcy"
        tw = {"A": TW[0], "Ay": TW[1]}
    h = hopping(a.Lx, a.Ly, a.tp, a.tpp, apbcx=a.apbcx, apbcy=a.apbcy, **tw)
    dh = hopping(a.Lx, a.Ly, a.tp, a.tpp, apbcx=a.apbcx, deriv=True, apbcy=a.apbcy, **tw) if a.A else None
    N = a.Lx * a.Ly
    params = init_params(h, a.Nup, a.Ndn, a.U, a.L, a.tau, a.af, a.seed, Lx=a.Lx)
    params["a"] = jnp.full((a.L, N), np.arccosh(np.exp(a.tau / a.L * a.U / 2)))
    if a.init and not a.mf:
        p0 = params
        params = jax.tree_util.tree_map(jnp.array, pickle.load(open(a.init, "rb")))
        if a.A and "Ti" not in params:
            params.update(Ti=p0["Ti"], phi_up_i=jnp.zeros_like(params["phi_up"]), phi_dn_i=jnp.zeros_like(params["phi_dn"]))
    dt = jnp.float32 if a.f32 else jnp.float64
    cast = (lambda t: jax.tree_util.tree_map(lambda x: x.astype(jnp.float32), t)) if a.f32 else (lambda t: t)
    h = h.astype(np.complex64 if np.iscomplexobj(h) else np.float32) if a.f32 else h
    dh = None if dh is None else (dh.astype(np.complex64) if a.f32 else dh)
    eloc_fn, logdens, _ = make_funcs(h, a.U, 0.0, dh)
    if a.nambu:
        import vafqmc_nambu as vn
        _, _, _, logdens_n, eloc_fn = vn.make_funcs(h, a.U, a.mu, dh)
        if a.nproj:
            assert a.n0 % 2 == 0 and a.n0 > 0, "--n0 must be even (singlet BCS state has only even N)"
            eloc_fn = vn.make_proj(h, a.U, a.n0, a.nproj)
            print(f"number projection onto N0 = {a.n0} with Nq = {a.nproj} phase points " + ("(sampling with the PROJECTED weight |w_proj|)" if a.psample else "(sampling with the unprojected weight, reweighted)"), flush=True)
    lw1 = (lambda p, x: logdens_n(p, x)) if a.nambu else (lambda p, x: logdens(p, x) + 0.5 * jnp.sum(x ** 2))   # log|O|
    assert not a.psample or (a.nambu and a.nproj), "--psample needs --nambu --nproj"
    if a.psample: lw1 = lambda p, x: eloc_fn(p, x)[2]   # sampling density = projected |w_proj| -> all reweighting factors are 1
    if a.allflip:
        assert a.iters == 0 and not (a.phase or a.psample or a.jfield or a.flipavg), "--allflip: evaluation only"
        lw1 = vn.make_logdens_allflip() if a.nambu else __import__("vafqmc_ising").make_logdens_allflip()
    if a.phase:
        assert a.nambu and not a.psample and a.iters == 0, "--phase: evaluation of Nambu states only"
        lw1 = vn.make_logdens_phase(a.Lx * a.Ly, a.phase)
    Bld = lambda p: p
    if a.nambu:
        params, Bld = vn.nambu_builder(a.Lx, a.Ly, a.Nup + a.Ndn, a.U, a.mf, a.tau, a.tp, a.tpp, a.apbcx, (TW[0] if (a.tsx or a.tsy or a.wind) else a.A), mu0=a.mu0, d0=a.dd0,
                                       af0=a.af0, phibreak=a.phibreak, seed=a.seed, Ay=TW[1], wind=WIND,
                                       stripe=a.stripe, stripe_dir=a.stripe_dir, m0=a.stripe_m0, v0=a.stripe_v0, af=a.af)
        if a.tsx or a.tsy or a.wind: print(f"twist theta = 2 pi ({a.tsx}, {a.tsy}), pair winding {WIND}", flush=True)
        if a.init: params = jax.tree_util.tree_map(jnp.array, pickle.load(open(a.init, "rb")))
        a.L = a.mf
    elif a.mf:
        from vafqmc_mf import make_builder
        params, Bld = make_builder(a.Lx, a.Ly, a.Nup, a.Ndn, a.U, a.mf, a.tau, a.tp, a.tpp, a.apbcx, a.A, af0=a.af0, af=a.af, seed=a.seed, phifree=a.phifree, phibreak=a.phibreak,
                                   apbcy=a.apbcy, stripe=a.stripe, stripe_dir=a.stripe_dir, m0=a.stripe_m0, v0=a.stripe_v0, twist_dir=a.twist_dir, af_off=a.af_off)
        if a.init:
            params = jax.tree_util.tree_map(jnp.array, pickle.load(open(a.init, "rb")))
        a.L = a.mf
    if a.jfield or "K" in params:
        assert a.mf and not a.psample, "--jfield needs --mf and does not work with --psample"
        k0 = np.zeros((max(a.jfield, np.shape(params.get("K", np.zeros((0, a.L))))[0]), a.L))
        if "K" in params: k0[:params["K"].shape[0]] = params["K"]
        params["K"] = jnp.asarray(k0); vafqmc.set_field_nb(a.Lx, a.Ly, k0.shape[0]); B0_ = Bld
        def Bld(th): return dict(B0_(th), K=th["K"])
        Bld.__dict__.update(B0_.__dict__); print(f"field coupling K: {k0.shape[0]} shell(s), start {k0.round(3).tolist()}", flush=True)
    if a.set:   # e.g. alpha0:4=0.1
        for item in a.set.split(","):
            kk, val = item.split("="); key, _, idx = kk.partition(":")
            v = np.array(params[key], dtype=float); v.reshape(-1)[int(idx) if idx else ...] = float(val); params[key] = jnp.asarray(v)   # flat index (K: shell * layers + layer)
        print("set:", a.set, flush=True)
    flat0, unrav = ravel_pytree(params); npar = flat0.size
    pdiag = getattr(Bld, "phi_diag", None) if a.mf else None
    pgap = getattr(Bld, "phi_gap", None) if a.mf else None
    if a.phi_gap > 0 and pgap is not None: print(f"phi_MF gap of the start parameters: {pgap(params):.4f} (guard {a.phi_gap})", flush=True)
    pbad = lambda th: (lambda r: r is not None and any((w < a.phi_guard) or (not lo) for w, lo in r))(pdiag(th))
    if a.mu_center:
        assert a.nambu and a.nproj, "--mu_center needs --nambu --nproj"
        if "alpha:4" not in a.freeze.split(","): a.freeze = ",".join([t for t in a.freeze.split(",") if t] + ["alpha:4"])
    if a.freeze_phi or a.freeze:
        mk = {k_: np.ones(np.shape(v_)) for k_, v_ in params.items()}
        if a.freeze_phi:
            for k_ in ("alpha0", "sm0", "sv0"):
                if k_ in mk: mk[k_][...] = 0.0
        for item in [t for t in a.freeze.split(",") if t]:
            key, _, idx = item.partition(":")
            if idx: mk[key].reshape(-1)[int(idx)] = 0.0
            else: mk[key][...] = 0.0
        fmask = ravel_pytree({k_: jnp.asarray(v_) for k_, v_ in mk.items()})[0]
        print(f"frozen entries: {int(np.sum(np.asarray(fmask) == 0))} ({a.freeze or 'phi'})", flush=True)
    pocc = getattr(Bld, "phi_occ", None) if a.mf else None
    def occ_jump(th_old, th_new):
        o1, o2 = pocc(th_old), pocc(th_new)
        if o1 is None: return None
        ov = [float(np.sum(np.abs(np.conj(u).T @ w) ** 2)) for u, w in zip(o1, o2)]
        return ov if any(x < u.shape[1] - 0.5 for x, u in zip(ov, o1)) else None
    nrej = 0
    if a.phi_guard > 0 and pdiag is not None and pbad(params): print(f"WARNING: phi_guard already violated by the start parameters: {pdiag(params)}", flush=True)
    sweep = (vn.make_sweep_proj(a.n0, a.nproj, a.cchunk, a.kdelay) if a.psample else vn.make_sweep(a.phase)) if a.nambu else make_sweep()

    def local_parts(params, xs, lws):
        params = cast(Bld(params))
        n = xs.shape[0]; ch = min(a.chunk, n)
        f = jax.checkpoint(jax.vmap(eloc_fn, in_axes=(None, 0)), prevent_cse=False)
        el, sg, lw = lax.map(lambda xc: f(params, xc), xs.reshape(n // ch, ch, *xs.shape[1:]))
        el, sg, lw = el.reshape(-1), sg.reshape(-1), lw.reshape(-1)
        el, sg, lw = el.astype(jnp.complex128 if jnp.iscomplexobj(el) else jnp.float64), sg.astype(jnp.complex128 if jnp.iscomplexobj(sg) else jnp.float64), lw.astype(jnp.float64)
        rw = jnp.exp(lw - lax.stop_gradient(lw if a.psample else lws))   # --psample: sampled with |w_proj| -> rw = 1
        A = lax.psum(jnp.sum(jnp.real(el * sg) * rw), "d"); B = lax.psum(jnp.sum(jnp.real(sg) * rw), "d")
        C = lax.psum(jnp.sum(rw), "d")
        return (A, B, C), (el, sg * rw)
    parts = jax.shard_map(local_parts, mesh=mesh, in_specs=(P(), P("d"), P("d")),
                          out_specs=((P(), P(), P()), (P("d"), P("d"))), check_vma=False)

    @jax.jit
    def batch_grad(params, xs):
        lws = lwv(cast(Bld(params)), xs)
        (A, B, C), aux = parts(params, xs, lws)
        gA, gB, gC = jax.jacrev(lambda p: parts(p, xs, lws)[0])(params)
        return A, B, C, ravel_pytree(gA)[0], ravel_pytree(gB)[0], ravel_pytree(gC)[0], aux

    def local_O(flat, xs):
        n = xs.shape[0]; ch = min(a.chunk, n)
        g1 = lambda x: jax.grad(lambda ff: lw1(cast(Bld(unrav(ff))), x).astype(jnp.float64))(flat)
        O = lax.map(lambda xc: jax.vmap(g1)(xc), xs.reshape(n // ch, ch, *xs.shape[1:])).reshape(n, -1)
        return lax.psum(O.sum(0), "d"), lax.psum(O.T @ O, "d")
    O_stats = jax.jit(jax.shard_map(local_O, mesh=mesh, in_specs=(P(), P("d")), out_specs=(P(), P()), check_vma=False))

    def local_Op(flat, xs):   # --nproj: SR metric of the PROJECTED state: O = d log|w_proj|/dtheta, weights |w_proj|/|w_sampled|
        n = xs.shape[0]; ch = min(a.chunk, n)
        def g1(x):
            lwp, O = jax.value_and_grad(lambda ff: eloc_fn(cast(Bld(unrav(ff))), x)[2].astype(jnp.float64))(flat)
            return O, lwp - lw1(cast(Bld(unrav(flat))), x).astype(jnp.float64)
        O, dl = lax.map(lambda xc: jax.vmap(g1)(xc), xs.reshape(n // ch, ch, *xs.shape[1:]))
        O = O.reshape(n, -1); w = jnp.exp(dl.reshape(-1))
        return lax.psum((w[:, None] * O).sum(0), "d"), lax.psum((w[:, None] * O).T @ O, "d"), lax.psum(w.sum(), "d")
    O_stats_p = jax.jit(jax.shard_map(local_Op, mesh=mesh, in_specs=(P(), P("d")), out_specs=(P(), P(), P()), check_vma=False))
    # fused gradient (perf review 17.12., GPU-checked: 3.2x per iteration on 16x8) + SR statistics (VAFQMC_FUSED=0 -> original batch_grad + O_stats)
    # only for few parameters (Sorella ansatz, --mf without --phifree): J = d dense / d theta has npar columns
    use_fused = (not a.adam) and (not a.nproj or a.nambu) and a.lr > 0 and npar <= 128 and os.environ.get("VAFQMC_FUSED", "1") == "1"
    if use_fused:
        from vafqmc_fast import make_fused
        fprep, fused = make_fused(cast=cast, Bld=Bld, unrav=unrav, mesh=mesh, chunk=a.chunk, h=h, U=a.U, nambu=a.nambu, proj=((a.n0, a.nproj, a.psample) if a.nproj else None))
    print(f"gradient path: {'fused (vafqmc_fast.py)' if use_fused else 'original batch_grad + O_stats'}", flush=True)
    if a.nambu and a.lr > 0 and not use_fused:
        print("WARNING: --nambu on the original gradient path (~3x slower per iteration).", flush=True)
    assert not (a.n_target and not (a.nambu and use_fused)), "--n_target needs --nambu and the fused gradient path"
    mu_cur = a.mu; mu_hist = []

    @jax.jit
    def sr_solve(Osum, OO, n, g, eps_rel):
        m = Osum / n; S = OO / n - jnp.outer(m, m)
        dS = jnp.diag(S)
        reg = eps_rel * (dS + 1e-4 * jnp.mean(dS)) if a.diagshift else eps_rel * jnp.mean(dS) * jnp.ones_like(dS)
        c = jnp.linalg.cholesky(S + jnp.diag(reg))
        d = jax.scipy.linalg.cho_solve((c, True), g)
        return d, d @ (S @ d)

    def cvmap(f, x):   # vmap in chunks of a.chunk (lax.map over chunks): bounds the memory of the evaluation estimators
        n_ = x.shape[0]; ch = min(a.chunk, n_)
        out = jax.lax.map(lambda xc: jax.vmap(f)(xc), x.reshape(n_ // ch, ch, *x.shape[1:]))
        return jax.tree_util.tree_map(lambda t: t.reshape(n_, *t.shape[2:]), out)

    def lwv(p, x):   # sampling log density per sample, chunked; --psample: not needed (rw = 1), zeros
        if a.psample: return jnp.zeros(x.shape[0], jnp.float64)
        return cvmap(lambda xx: lw1(p, xx), x).astype(jnp.float64)
    rwf = (lambda l, lw0: jnp.ones_like(l)) if a.psample else (lambda l, lw0: jnp.exp(l - lw0))

    @jax.jit
    def batch_eval(params, xs):
        return parts(params, xs, lwv(cast(Bld(params)), xs))[1]

    opt = optax.adam(a.lr); ost = opt.init(flat0)
    key = jax.random.PRNGKey(a.seed); key, k = jax.random.split(key)
    xs = jax.device_put(jnp.where(jax.random.bernoulli(k, 0.5, (a.chains, 2, a.L, N)), 1.0, -1.0).astype(dt), shard)
    print(f"VAFQMC-par {a.Lx}x{a.Ly} {a.Nup}+{a.Ndn} U={a.U} tp={a.tp} tpp={a.tpp} apbcx={a.apbcx} apbcy={a.apbcy} stripe={a.stripe}{a.stripe_dir if a.stripe else ''} A={a.A}{a.twist_dir} L={a.L} tau={a.tau} "
          f"params={npar} devices={nd} chains={a.chains} nsub={a.nsub} (samples/it {a.chains * a.nsub})", flush=True)
    if a.mu_center:
        nbf = jax.jit(lambda p, x: jnp.mean(cvmap(lambda xx: eloc_fn.nbar(p, xx), x).astype(jnp.float64)))
        nbe = jax.jit(lambda p, x: jnp.max(cvmap(lambda xx: eloc_fn.nbar_edge(p, xx), x[:64]).astype(jnp.float64)))
        def center(params):   # returns (params with shifted propagator mu, Nbar before the shift)
            nb = float(nbf(cast(Bld(params)), xs))
            al = np.array(params["alpha"], dtype=float); al[4] -= a.mu_center * (nb - a.n0)
            return dict(params, alpha=jnp.asarray(al)), nb
    t0 = time.time()
    for b in range(a.burn):
        key, k = jax.random.split(key); xs, acc = sweep(k, cast(Bld(params)), xs)
        if a.mu_center and b % 5 == 4:
            params, nb_ = center(params)
            if b % 25 == 24:
                ed_ = float(nbe(cast(Bld(params)), xs))
                print(f"burn {b + 1}: Nbar_unproj {nb_:.2f} -> propagator mu {float(params['alpha'][4]):.4f}, aliasing edge weight {ed_:.1e}"
                      + ("  WARNING: N distribution reaches |N - N0| = Nq, increase --nproj" if ed_ > 1e-2 else ""), flush=True)
    print(f"burn-in {a.burn} sweeps, acc {float(acc):.2f}, {time.time()-t0:.1f}s", flush=True)
    hist = []; s_first = s_prev = None
    for it in range(1, a.iters + 1):
        A = B = C = 0.0; gA = gB = gC = 0.0; Osum = 0.0; OO = 0.0; Wsum = 0.0; els, sgs = [], []
        pc = cast(Bld(params))
        nsub_it = a.nsub
        if a.nsub_max > a.nsub and s_prev is not None:
            nsub_it = int(min(a.nsub_max, max(a.nsub, round(a.nsub * (s_first / max(s_prev, 1e-3)) ** 2))))
        if use_fused:
            d0, Jd = fprep(ravel_pytree(params)[0], mu_cur); NSsum = 0.0   # E = expm(-T), phi, a and d/dtheta of them: once per iteration
        for sb in range(nsub_it):
            for _ in range(a.sweeps):
                key, k = jax.random.split(key); xs, acc = sweep(k, pc, xs)
            if use_fused:
                A_, B_, C_, gA_, gB_, gC_, o1, o2, (el, sg), NS_ = fused(d0, Jd, xs); NSsum = NSsum + NS_
                if a.nproj: Wsum = Wsum + NS_   # projected: NS_ slot carries sum of reweighting factors
                Osum = Osum + o1; OO = OO + o2
            else:
                A_, B_, C_, gA_, gB_, gC_, (el, sg) = batch_grad(params, xs)
            A += A_; B += B_; C += C_; gA = gA + gA_; gB = gB + gB_; gC = gC + gC_
            els.append(np.asarray(el)); sgs.append(np.asarray(sg))
            if a.lr > 0 and not a.adam and not use_fused:
                if a.nproj:
                    o1, o2, w_ = O_stats_p(ravel_pytree(params)[0], xs); Osum = Osum + o1; OO = OO + o2; Wsum = Wsum + w_
                else:
                    o1, o2 = O_stats(ravel_pytree(params)[0], xs); Osum = Osum + o1; OO = OO + o2
        E = A / B; g = (gA - E * gB) / B
        sbar = B / C
        ninfo = ""
        if a.nambu and use_fused and not a.nproj:   # <N> of this iteration (same samples), mu feedback towards n_target
            Nbar = float(NSsum / B); mu_used = mu_cur
            if a.n_target: mu_cur = mu_cur + a.mu_gain * (a.n_target - Nbar)
            mu_hist.append((it, mu_used, Nbar, float(E))); ninfo = f"<N>={Nbar:.3f} mu={mu_used:.4f} <H>~{float(E) + mu_used * Nbar:.4f} "
        s_prev = float(sbar); s_first = s_first if s_first is not None else s_prev
        if a.sign_target > 0 and sbar < a.sign_target:   # d/dtheta lam (t - B/C)^2
            g = g - 2 * a.sign_lam * (a.sign_target - sbar) * (gB * C - B * gC) / C ** 2
        if a.adam:
            upd, ost = opt.update(g, ost); step = -upd; kl = 0.0; nrm = float(jnp.linalg.norm(step))
        else:
            d, dSd = sr_solve(Osum, OO, (Wsum if a.nproj else a.chains * nsub_it), g, a.sr_eps)
            lr_it = a.lr / (1 + it / a.decay) if a.decay > 0 else a.lr
            step = lr_it * d; nrm = float(jnp.linalg.norm(step)); kl = lr_it ** 2 * float(dSd)
        kl_lim = a.kl * (lr_it / a.lr) ** 2 if (a.kl_decay and not a.adam) else a.kl
        if a.kl > 0 and kl > kl_lim: step = step * np.sqrt(kl_lim / kl)
        if nrm > a.maxstep: step = step * (a.maxstep / nrm)
        if a.freeze_phi or a.freeze: step = step * fmask
        pnew = unrav(ravel_pytree(params)[0] - step)
        if a.phi_guard > 0 and pdiag is not None and pbad(pnew):
            nrej += 1; print(f"it {it}: step rejected by phi_guard {pdiag(pnew)} (rejections {nrej})", flush=True)
        elif a.phi_gap > 0 and pgap is not None and pgap(pnew) < a.phi_gap:
            nrej += 1; print(f"it {it}: step rejected by phi_gap: gap {pgap(pnew):.4f} (rejections {nrej})", flush=True)
        elif a.phi_occ and pocc is not None and occ_jump(params, pnew) is not None:
            nrej += 1; print(f"it {it}: step rejected by phi_occ: subspace overlap {occ_jump(params, pnew)} (rejections {nrej})", flush=True)
        else:
            params = pnew
        if a.mu_center:
            params, nb_ = center(params); ninfo = ninfo + f"Nbar_u={nb_:.2f} mu_prop={float(params['alpha'][4]):.4f} "
        if a.navg and it > a.iters - a.navg:
            pf = ravel_pytree(params)[0]; pavg = pf if it == a.iters - a.navg + 1 else pavg + pf
        if it % a.every == 0 or it == 1:
            Em, err, s = stats(np.concatenate(els), np.concatenate(sgs), nblk=16)
            if a.nproj: ninfo = f"s_proj={s / np.abs(np.concatenate(sgs)).mean():.3f} " + ninfo   # sign of the projected ensemble (without the mean weight of the sector N0)
            hist.append((it, Em, err, s, float(acc), nrm))
            print(f"it {it}: E={Em:.5f} +- {err:.5f}  E/N={Em/N:.5f}  <s>={s:.3f}  acc={float(acc):.2f}  |step|={nrm:.3g} |g|={float(jnp.linalg.norm(g)):.3g} kl={kl:.2e} "
                  f"{'nsub=' + str(nsub_it) + ' ' if a.nsub_max > a.nsub else ''}{ninfo}({time.time()-t0:.0f}s)", flush=True)
            pickle.dump(jax.tree_util.tree_map(np.asarray, params), open(a.tag + ".pkl", "wb"))
            if a.mf:
                print("   theta:", {k_: np.round(np.asarray(v_), 4).tolist() for k_, v_ in params.items() if np.size(v_) < 20}, flush=True)
    if a.navg and a.iters >= a.navg:
        params = unrav(pavg / a.navg)
        print(f"parameters averaged over the last {a.navg} iterations", flush=True)
    if pgap is not None and pgap(params) is not None: print(f"phi_MF gap of the final parameters: {pgap(params):.4f}", flush=True)
    if pdiag is not None and pdiag(params) is not None: print(f"phi_MF selection of the final parameters (min overlap, = lowest): {pdiag(params)}", flush=True)
    pickle.dump(jax.tree_util.tree_map(np.asarray, params), open(a.tag + ".pkl", "wb"))
    res = {"Lx": a.Lx, "Ly": a.Ly, "Nup": a.Nup, "Ndn": a.Ndn, "U": a.U, "tp": a.tp, "tpp": a.tpp, "apbcx": a.apbcx, "apbcy": a.apbcy, "stripe": a.stripe, "stripe_dir": a.stripe_dir, "A": a.A, "twist_dir": a.twist_dir, "af_off": a.af_off, "tsx": a.tsx, "mu_e": a.mu_e, "tsy": a.tsy, "wind": list(WIND),
           "L": a.L, "tau": a.tau, "iters": a.iters, "chains": a.chains, "nsub": a.nsub, "lr": a.lr, "hist": hist, "fields": "ising-par", "f32": a.f32, "qr": int(os.environ.get("VAFQMC_QR", "0")), "sign_target": a.sign_target, "mu_start": a.mu, "mu_final": mu_cur, "n_target": a.n_target, "mu_hist": mu_hist}
    if a.neval:
        els, sgs, jls, nls, ehs = [], [], [], [], []
        if a.nambu and not a.nproj:
            nlf = jax.jit(jax.shard_map(lambda p, x: jax.vmap(eloc_fn.nloc, in_axes=(None, 0))(p, x)[0], mesh=mesh,
                                        in_specs=(P(), P("d")), out_specs=P("d"), check_vma=False))
        if a.rho_a:
            assert a.mf and not a.A and not a.phifree, "--rho_a: Sorella ansatz (--mf), base twist only via --tsx/--tsy (Nambu)"
            assert a.nambu or not (a.tsx or a.tsy or a.wind)
            from vafqmc_rho import hop_derivs, make_rho_local, make_rho_factor, make_rho_factors
            assert not a.rho_fac or not (a.nproj or a.sectors or a.rho_q or a.wind or (a.rho_fac2 or not a.nambu) and {abs(a.tsx), abs(a.tsy)} - {0.0, 0.5}), "--rho_fac: canonical or unprojected Nambu states, uniform mode only; general twists only Nambu with one factor"
            ncol = 16 if a.rho_fac2 else (10 if a.nambu else 6) if a.rho_fac else 3; G2 = np.stack([1 - np.arange(a.mf + 1) / a.mf, np.arange(a.mf + 1) / a.mf]); mk_n = (lambda *t: vn.make_rho_factors_n(*t, G2)) if a.rho_fac2 else (lambda *t: vn.make_rho_factor_n(*t)); mk_c = (lambda *t: make_rho_factors(*t, G2)) if a.rho_fac2 else make_rho_factor
            ctype = jnp.complex64 if a.f32 else jnp.complex128
            rho_f, rho_dp, rho_acc = {}, {}, {}; sec_acc = collections.defaultdict(list); sec_bl = {}
            rho_modes = ([] if a.rho_q_only else [0]) + [int(t) for t in a.rho_q.split(",") if t.strip()]
            for dd, mm in [(d_, m_) for d_ in a.rho_dir for m_ in rho_modes]:
                h0_, dh0_, d2h0_ = hop_derivs(a.Lx, a.Ly, a.tp, a.tpp, a.apbcx, a.apbcy, dd, mm, *(TW if (a.tsx or a.tsy or a.wind) else (0.0, 0.0)))
                if a.sectors:
                    assert a.nambu and not a.nproj and a.n0 % 2 == 0 and a.n0 > 0 and a.sectors < 8, "--sectors: unprojected Nambu run with --n0 (even)"
                    secN = [a.n0 + 2 * k_ for k_ in range(-a.sectors, a.sectors + 1)]
                    rl_ = vn.make_rho_local_n(dh0_.astype(ctype), d2h0_.astype(ctype), sectors=(secN, 16, h, a.U))
                elif a.nambu and a.rho_fac: rl_ = mk_n(jnp.asarray(h0_).astype(ctype), dh0_.astype(ctype), d2h0_.astype(ctype), a.U)
                elif a.nambu:
                    rl_ = vn.make_rho_local_n(dh0_.astype(ctype), d2h0_.astype(ctype), (a.n0, a.nproj) if a.nproj else None)
                elif a.rho_fac: rl_ = mk_c(jnp.asarray(h).astype(ctype), dh0_.astype(ctype), d2h0_.astype(ctype), a.U)
                else:
                    rl_ = make_rho_local(dh0_.astype(ctype), d2h0_.astype(ctype))
                def _rl(p, dp, x, rl_=rl_):   # per sample (X = l' J_L + J_L', J_L, l'): base twist != 0 needs <J> and <l'> too
                    n_ = x.shape[0]; ch = min(a.chunk, n_)
                    if a.sectors: return jax.lax.map(lambda xc: jax.vmap(lambda xx: rl_(p, dp, xx))(xc), x.reshape(n_ // ch, ch, *x.shape[1:])).reshape(n_, len(secN) + 1, 5)
                    X = jax.lax.map(lambda xc: jax.vmap(lambda xx: jnp.stack(rl_(p, dp, xx)).astype(jnp.complex128))(xc), x.reshape(n_ // ch, ch, *x.shape[1:]))
                    return X.reshape(n_, ncol)
                rho_f[(dd, mm)] = jax.jit(jax.shard_map(_rl, mesh=mesh, in_specs=(P(), P(), P("d")), out_specs=P("d"), check_vma=False))
                rho_dp[(dd, mm)] = jax.tree_util.tree_map(lambda t: t.astype(ctype), Bld.dA(params, dd, mm)); rho_acc[(dd, mm)] = []
                if a.rho_fac and a.f32:   # near a zero of w the terms of the second derivative (~1/w^3) cancel down to 1/w: such samples are recomputed in double precision
                    c128 = lambda t: jnp.asarray(t).astype(jnp.complex128)
                    rl64 = (mk_n(c128(h0_), c128(dh0_), c128(d2h0_), a.U) if a.nambu else mk_c(c128(h), c128(dh0_), c128(d2h0_), a.U))
                    fac64 = globals().setdefault("_fac64", {}); fac64[(dd, mm)] = (jax.jit(jax.vmap(lambda p, dp, x, rl64=rl64: jnp.stack(rl64(p, dp, x)), (None, None, 0))), jax.tree_util.tree_map(c128, Bld.dA(params, dd, mm)), [])
        if a.A:
            jloc = jax.jit(jax.shard_map(lambda p, x: jax.vmap(eloc_fn.jloc, in_axes=(None, 0))(p, x)[0], mesh=mesh,
                                         in_specs=(P(), P("d")), out_specs=P("d"), check_vma=False))
        if a.pair_s:
            assert a.nambu, "--pair_s needs --nambu"
            Tmap = np.array([[((i % a.Lx + r % a.Lx) % a.Lx) + a.Lx * ((i // a.Lx + r // a.Lx) % a.Ly) for i in range(N)] for r in range(N)])   # site i + r
            Tj = jnp.asarray(Tmap)
            def _psw(p, x, lw0):
                d, C, ph, l = cvmap(lambda xx: eloc_fn.pairs(p, xx), x)
                w = ph.astype(jnp.complex128) * rwf(l.astype(jnp.float64), lw0)
                Pr = jax.vmap(lambda Cm: jnp.mean(Cm[jnp.arange(N)[None, :], Tj], axis=1))(C)       # (b, N): P(r) = mean_i C[i, i+r]
                return d.astype(jnp.complex128) * w, Pr.astype(jnp.complex128) * w[:, None], w
            psf = jax.jit(jax.shard_map(_psw, mesh=mesh, in_specs=(P(), P("d"), P("d")), out_specs=(P("d"), P("d"), P("d")), check_vma=False))
            lwps = jax.jit(lwv)
            ps_d, ps_P, ps_w = [], 0.0, []
        if a.corr:
            rr = np.array([(i % a.Lx, i // a.Lx) for i in range(N)], float)
            qq = np.array([(2 * np.pi * m / a.Lx, 2 * np.pi * k / a.Ly) for k in range(a.Ly) for m in range(a.Lx)])
            Fq = jnp.asarray(np.exp(1j * qq @ rr.T)).astype(jnp.complex64 if a.f32 else jnp.complex128)
            def _cw(p, x, lw0):   # A * sign * rw per sample, rw = w_eval / w_sampled (as in batch_eval)
                c, sgn, l = cvmap(lambda xx: eloc_fn.corr(p, xx, Fq), x)
                return c.astype(jnp.complex128) * (sgn.astype(jnp.complex128) * rwf(l.astype(jnp.float64), lw0))[:, None]
            cf = jax.jit(jax.shard_map(_cw, mesh=mesh, in_specs=(P(), P("d"), P("d")), out_specs=P("d"), check_vma=False))
            lwf = jax.jit(lwv)
            cacc, sacc = 0.0, 0.0
        if a.pair:
            from vafqmc import pair_spec
            pdisp = [(0, d) for d in range(2, a.Ly // 2 + 1)] + [(d, 0) for d in range(2, a.Lx // 2 + 1)] + ([(2, 2)] if a.Ly > 2 else [])
            pspec = pair_spec(a.Lx, a.Ly, pdisp, a.apbcx, a.apbcy, WIND)
            def _pw(p, x, lw0):
                c, sgn, l = cvmap(lambda xx: eloc_fn.pair(p, xx, pspec), x)
                return c.astype(jnp.complex128) * (sgn.astype(jnp.complex128) * rwf(l.astype(jnp.float64), lw0))[:, None]
            pf = jax.jit(jax.shard_map(_pw, mesh=mesh, in_specs=(P(), P("d"), P("d")), out_specs=P("d"), check_vma=False))
            lwp = jax.jit(lwv)
            pacc, psacc = 0.0, 0.0
            if a.nambu:   # normal G(r) (per chain sums of G sign rw) -> P_d^GG and the vertex part P_d - P_d^GG
                Tj = jnp.asarray(np.array([[((i % a.Lx + r % a.Lx) % a.Lx) + a.Lx * ((i // a.Lx + r // a.Lx) % a.Ly) for i in range(N)] for r in range(N)]))
                def _gw(p, x, lw0):
                    g, sgn, l = cvmap(lambda xx: eloc_fn.gr(p, xx, Tj), x)
                    return g.astype(jnp.complex128) * (sgn.astype(jnp.complex128) * rwf(l.astype(jnp.float64), lw0))[:, None]
                gfn = jax.jit(jax.shard_map(_gw, mesh=mesh, in_specs=(P(), P("d"), P("d")), out_specs=P("d"), check_vma=False))
                gacc = 0.0
        if a.h2:
            def _h2(p, x, lw0):
                e, h2, sgn, l = cvmap(lambda xx: eloc_fn.h2(p, xx), x)
                sw = sgn.astype(jnp.complex128) * rwf(l.astype(jnp.float64), lw0)
                return e.astype(jnp.complex128), h2.astype(jnp.complex128), sw
            h2f = jax.jit(jax.shard_map(_h2, mesh=mesh, in_specs=(P(), P("d"), P("d")), out_specs=(P("d"), P("d"), P("d")), check_vma=False))
            lwh = jax.jit(lwv)
            h2e, h2h, h2w = [], [], []
        assert not (a.flipavg and (a.A or a.pair or a.pair_s or a.corr or a.h2 or a.psample)), "--flipavg: only E, <N> and --rho_a"
        lw_s = jax.jit(lwv); lws_ = []
        for _ in range(a.neval):
            for _ in range(a.sweeps):
                key, k = jax.random.split(key); xs, acc = sweep(k, cast(Bld(params)), xs)
            if a.flipavg:   # partner = one random flip of bra or ket (symmetric proposal), both enter as separate measurements with weights 2 |w|/(|w| + |w'|)
                key, k = jax.random.split(key); sh = xs.shape; c_ = np.arange(sh[0]); f_ = np.asarray(jax.random.randint(k, (sh[0],), 0, int(np.prod(sh[1:]))))
                y_ = np.array(xs).reshape(sh[0], -1); y_[c_, f_] *= -1; ys = jax.device_put(jnp.asarray(y_.reshape(sh), xs.dtype), xs.sharding)
                pc = cast(Bld(params)); l1, l2 = (np.asarray(lw_s(pc, z)).astype(float) for z in (xs, ys)); lam = 1 / (1 + np.exp(np.clip(l1 - l2, -700, 700)))
                pts = ((xs, 2 * (1 - lam)), (ys, 2 * lam))
            elif a.allflip:   # one random flip (or none): distribution pi
                key, k = jax.random.split(key); sh = xs.shape; nf_ = int(np.prod(sh[1:])); f_ = np.asarray(jax.random.randint(k, (sh[0],), 0, nf_ + 1)); y_ = np.array(xs).reshape(sh[0], -1); c_ = np.where(f_ < nf_)[0]; y_[c_, f_[c_]] *= -1
                pts = ((jax.device_put(jnp.asarray(y_.reshape(sh), xs.dtype), xs.sharding), 1.0),)
            else: pts = ((xs, 1.0),)
            for z, fac in pts:
                el, sg = batch_eval(params, z)
                els.append(np.asarray(el)); sgs.append(np.asarray(sg) * fac)
                if a.flipavg or a.dump: lws_.append((l1 if z is xs else l2) if a.flipavg else np.asarray(lw_s(cast(Bld(params)), z)).astype(float))
                if a.rho_a:
                    for kk in rho_f:
                        Fz = np.asarray(rho_f[kk](cast(Bld(params)), rho_dp[kk], z))
                        if a.rho_fac and a.f32:
                            l_ = np.abs(Fz[:, 2]); s_ = np.abs(np.asarray(sg)) * fac; ix_ = np.where((l_ > 6 * np.median(l_)) | (s_ < 0.05 * np.median(s_)))[0]; f64, dp64, log64 = fac64[kk]; Fz = np.array(Fz)
                            for k0 in range(0, len(ix_), 8):   # batches of 8, the last one filled up
                                j_ = ix_[k0:k0 + 8]; G_ = np.asarray(f64(Bld(params), dp64, jnp.asarray(np.asarray(z)[np.resize(j_, 8)], jnp.float64)))[:len(j_)]
                                iy = 7 if a.rho_fac2 else 4; hh = lambda F: np.real(np.asarray(sg)[j_] * (F[:, iy] - np.real(np.asarray(el)[j_]) * F[:, iy + 1])); log64.append(np.stack([np.abs(np.asarray(sg)[j_]), hh(Fz[j_]), hh(G_), np.real(np.asarray(sg)[j_] * (Fz[j_, 0] - G_[:, 0]))], 1)); Fz[j_] = G_
                        if a.sectors: sec_acc[kk].append(Fz * np.reshape(np.abs(np.asarray(sg)) * fac, (-1, 1, 1))); Fz = Fz[:, 0, [3, 1, 2]] / Fz[:, 0, :1]   # unprojected channel as (X, J, l')
                        rho_acc[kk].append(Fz)
                if a.nambu and not a.nproj: nls.append(np.asarray(nlf(cast(Bld(params)), z)))
            if a.A: jls.append(np.asarray(jloc(cast(Bld(params)), xs)))
            if a.pair:
                pc = cast(Bld(params))
                lw0_ = lwp(pc, xs)
                pacc = pacc + np.real(np.asarray(pf(pc, xs, lw0_))); psacc = psacc + np.real(np.asarray(sg))
                if a.nambu: gacc = gacc + np.asarray(gfn(pc, xs, lw0_))
            if a.h2:
                pc = cast(Bld(params)); e_, h_, w_ = h2f(pc, xs, lwh(pc, xs))
                h2e.append(np.asarray(e_)); h2h.append(np.asarray(h_)); h2w.append(np.asarray(w_))
            if a.pair_s:
                pc = cast(Bld(params)); d_, P_, w_ = psf(pc, xs, lwps(pc, xs))
                ps_d.append(np.asarray(d_)); ps_w.append(np.asarray(w_)); ps_P = ps_P + np.real(np.asarray(P_)).sum(0)
            if a.corr:   # per chain sums of Re(A sign) rw and Re(sign) rw (sg already contains rw; cf returns A*sign without rw)
                pc = cast(Bld(params))
                cacc = cacc + np.real(np.asarray(cf(pc, xs, lwf(pc, xs))))
                sacc = sacc + np.real(np.asarray(sg))
        el, sg = np.stack(els).T.reshape(-1), np.stack(sgs).T.reshape(-1)   # blocks over chain groups
        E, err, s = stats(el, sg, nblk=32)
        res.update(E=E, dE=err, sign=s, nsamp=len(el) // (2 if a.flipavg else 1), flipavg=a.flipavg)
        if a.dump: np.savez_compressed(a.tag + "_smp.npz", lw=np.stack(lws_).T, sg=np.stack(sgs).T, el=np.stack(els).T, **({"nl": np.stack(nls).T} if a.nambu and not a.nproj else {}),
                                       **({f"X_{k[0]}{k[1]}": np.transpose(np.stack(v), (1, 0, 2)) for k, v in rho_acc.items()} if a.rho_a else {}))   # (chains, rounds[, 3])
        if a.nproj:
            res.update(E_H=E, N=a.n0, projected=a.nproj)
            print(f"number-projected: <H> at N = {a.n0} = {E:.5f} +- {err:.5f} (average reweighting sign {s:.3f})", flush=True)
            r_ = np.abs(sg); sp_ = float(np.mean(np.real(sg)) / r_.mean()); ne_ = float(r_.mean() ** 2 / np.mean(r_ ** 2)); res.update(rw_mean=float(r_.mean()), sign_proj=sp_, neff=ne_)
            print(f"parts of <s> = {s:.3f}: sign of the projected ensemble {sp_:.3f} (cancellation) x mean weight |w_proj|/|w| {r_.mean():.3f} (weight in the sector N0, no cancellation); "
                  f"n_eff/n from the spread of the weights {ne_:.2f}", flush=True)
        elif a.nambu:
            nl = np.stack(nls).T.reshape(-1); Nm, dN, _ = stats(nl, sg, nblk=32)
            res.update(Omega=E, N=Nm, dN=dN, E_H=E + a.mu * Nm)
            print(f"grand canonical: <H - mu N> = {E:.5f} +- {err:.5f}, <N> = {Nm:.4f} +- {dN:.4f}, <H> = {E + a.mu * Nm:.5f} (mu = {a.mu})", flush=True)
        print(f"final: E={E:.5f} +- {err:.5f}  E/N={E/N:.6f}  <s>={s:.3f}  acc={float(acc):.2f} ({len(el)} samples)", flush=True)
        if a.A:
            J, dJ, _ = stats(np.stack(jls).T.reshape(-1), sg, nblk=32)
            res.update(J=J, dJ=dJ, rho_slope=J / (4 * N * a.A), drho=dJ / (4 * N * a.A))
            print(f"current <dH/dA> = {J:.5f} +- {dJ:.5f};  rho_slope = {J/(4*N*a.A):.4f} +- {dJ/(4*N*a.A):.4f}", flush=True)
        if a.rho_a:
            for (dd, mm) in rho_f:
                XJL = np.transpose(np.stack(rho_acc[(dd, mm)]), (1, 0, 2)).reshape(-1, ncol)     # (chains*rounds, 3 or 6), same order as sg
                if a.rho_fac2:   # block sums of w x (1, X, D, N, b1, b2, 3 x (Y1, Y2, YN), E): fac2_ana.py; then the columns of --rho_fac (one common factor)
                    nb_ = len(sg) // 32 * 32; res[f"fac2_{dd}"] = np.stack([np.real(t * sg[:nb_]).reshape(32, -1).sum(1) for t in [np.ones(nb_)] + [XJL[:nb_, k] for k in (0, 3, 4, *range(5, 16))] + [el[:nb_] + (a.mu * XJL[:nb_, 4] if a.nambu else 0)]], 1).tolist()
                    XJL = np.concatenate([XJL[:, :4], XJL[:, 7:10] + 2 * XJL[:, 10:13] + XJL[:, 13:16], XJL[:, 4:5]], 1)
                X = XJL[:, 0]; imx = float(np.max(np.abs(np.imag(X))) / (np.max(np.abs(X)) + 1e-30))
                # d<J>/dA = Re<w (l' J + J')>/Re<w> - Re<w J> Re<w l'>/Re<w>^2 (second term vanishes at zero base twist)
                nbk = 32; n_ = len(sg) // nbk * nbk
                Sw = np.real(sg[:n_]).reshape(nbk, -1).sum(1); SX, SJ, SL = (np.real(XJL[:n_, k] * sg[:n_]).reshape(nbk, -1).sum(1) for k in range(3))
                f_ = lambda w_, x_, j_, l_: x_ / w_ - (j_ / w_) * (l_ / w_)
                Xm = f_(Sw.sum(), SX.sum(), SJ.sum(), SL.sum())
                jkX = np.array([f_(Sw.sum() - Sw[k], SX.sum() - SX[k], SJ.sum() - SJ[k], SL.sum() - SL[k]) for k in range(nbk)])
                dX = np.sqrt((nbk - 1) * np.mean((jkX - jkX.mean()) ** 2))
                if a.tsx or a.tsy or a.wind:
                    res[f"J_{dd}_m{mm}"] = float(SJ.sum() / Sw.sum())
                nf = 4 * N * (1.0 if mm == 0 else 0.5)   # <cos^2> = 1/2 for the transverse modes
                key = f"rho_a_{dd}" if mm == 0 else f"rho_T_{dd}_m{mm}"
                res[key] = Xm / nf; res["d" + key] = dX / nf
                if a.rho_fac:
                    Bf = np.stack([Sw] + [np.real(t * sg[:n_]).reshape(nbk, -1).sum(1) for t in (XJL[:n_, 0], XJL[:n_, 3], XJL[:n_, 4], XJL[:n_, 5], el[:n_] + (a.mu * XJL[:n_, 7] if a.nambu else 0), *((XJL[:n_, 6], XJL[:n_, 7]) if a.nambu else ()), *([XJL[:n_, k_] for k_ in (1, 2, 8, 9)] if a.nambu and {abs(a.tsx), abs(a.tsy)} - {0.0, 0.5} else ()))], 1)   # block sums: w, X, D, Y1, Y2, E[, YN, N[, J, l', E1, N1 at a general twist]]
                    def gf(S, mu_=a.mu_e): X_, K_, Y1, Y2, E_, *q_ = S[1:] / S[0]; YN, N_, J_, l_, E1, N1 = [*q_, 0., 0., 0., 0., 0., 0.][:6]; b_ = X_ - K_ - J_ * l_; H_ = Y1 - mu_ * YN - (E_ - mu_ * N_) * Y2 - 2 * l_ * (E1 - E_ * l_ - mu_ * (N1 - N_ * l_)); return np.array([K_, K_ + b_, K_ + 2 * b_ + H_, K_ - b_ ** 2 / H_, -b_ / H_ * nf]) / nf
                    vf = gf(Bf.sum(0)); jf = np.array([gf(Bf.sum(0) - Bf[k]) for k in range(nbk)]); df = np.sqrt((nbk - 1) * np.mean((jf - jf.mean(0)) ** 2, axis=0))
                    if a.f32 and fac64[(dd, mm)][2]:
                        q_ = np.concatenate(fac64[(dd, mm)][2]); d_ = np.abs(q_[:, 1] - q_[:, 2]); k_ = np.argsort(-d_)[:3]
                        print(f"double precision for {len(q_)} of {n_} samples ({dd}); weight x second derivative, largest corrections (|weight|: single -> double): " + "; ".join(f"{q_[i, 0]:.1e}: {q_[i, 1]:.3g} -> {q_[i, 2]:.3g}" for i in k_)
                              + f"; sum of the corrections / N_samples / 4N {np.sum(q_[:, 1] - q_[:, 2]) / n_ / nf:+.4f} (current {np.sum(q_[:, 3]) / n_ / nf:+.5f})", flush=True)
                    res[f"fac_{dd}"] = dict(names=["rigid", "rho_a", "curvature", "best_factor", "factor"], v=vf.tolist(), dv=df.tolist(), blocks=Bf.tolist())
                    print(f"response factor {dd}: rigid {vf[0]:.4f}({df[0]:.4f})  rho_a {vf[1]:.4f}({df[1]:.4f})  energy curvature {vf[2]:.4f}({df[2]:.4f})  best factor {vf[4]:.2f}({df[4]:.2f}): rho = {vf[3]:.4f} +- {df[3]:.4f}", flush=True)
                if a.sectors:   # jackknife over the same 32 blocks; channels: unprojected, then the sectors
                    B_ = np.real(np.transpose(np.stack(sec_acc[(dd, mm)]), (1, 0, 2, 3)).reshape(-1, len(secN) + 1, 5)[:n_]).reshape(nbk, -1, len(secN) + 1, 5).sum(1); sec_bl[f"sec_{dd}{mm}"] = B_
                    np.savez(a.tag + "_sec.npz", N=secN, **sec_bl); dN_ = np.array(secN) - a.n0   # block sums (32, channels, 5), to combine runs
                    ok = B_[..., 0].sum(0)[1:] > 0.02 * B_[..., 0].sum(0)[0]   # fits and printout: only sectors with weight p_N > 0.02
                    def g_(S):   # weights p_N, rho_N, E_N, rho at N0 from a straight line / parabola through rho_N (weights p_N)
                        r_ = (S[:, 3] / S[:, 0] - S[:, 1] * S[:, 2] / S[:, 0] ** 2) / nf; p_ = S[1:, 0] / S[0, 0]; q_ = np.sqrt(np.clip(p_[ok], 1e-6, None))
                        ft = [np.polyfit(dN_[ok], r_[1:][ok], d_, w=q_)[-1] if ok.sum() > d_ else np.nan for d_ in (1, 2)]
                        return np.concatenate([p_, r_[1:], S[1:, 4] / S[1:, 0], ft, [r_[a.sectors + 1] - r_[0]]])
                    v_ = g_(B_.sum(0)); jv = np.array([g_(B_.sum(0) - B_[k]) for k in range(nbk)]); dv = np.sqrt((nbk - 1) * np.mean((jv - jv.mean(0)) ** 2, axis=0)); m_ = len(secN)
                    res[key + "_N"] = dict(N=secN, p=v_[:m_].tolist(), rho=v_[m_:2 * m_].tolist(), drho=dv[m_:2 * m_].tolist(), E=v_[2 * m_:3 * m_].tolist(), dE=dv[2 * m_:3 * m_].tolist(),
                                           fit1=[float(v_[-3]), float(dv[-3])], fit2=[float(v_[-2]), float(dv[-2])], proj_minus_unproj=[float(v_[-1]), float(dv[-1])])
                    print(f"{key} at fixed N: " + "  ".join(f"N={n}: p {v_[i]:.3f} rho {v_[m_ + i]:.4f}({dv[m_ + i]:.4f})" for i, n in enumerate(secN) if ok[i]), flush=True)
                    print(f"   N0 = {a.n0}: from a line {v_[-3]:.4f}({dv[-3]:.4f}), parabola {v_[-2]:.4f}({dv[-2]:.4f}) through the sectors;  fixed N0 - unprojected {v_[-1]:+.4f}({dv[-1]:.4f});  E(N0) {v_[2 * m_ + a.sectors]:.4f}({dv[2 * m_ + a.sectors]:.4f})", flush=True)
                lab = ("(d<J>/dA at fixed theta, base twist " + (f"2pi({a.tsx},{a.tsy})" if (a.tsx or a.tsy) else "0") + ")") if mm == 0 else f"(transverse, q = 2pi*{mm}/L_perp)"
                print(f"{key} {lab} = {Xm/nf:.4f} +- {dX/nf:.4f}   (max |Im X|/|X| {imx:.1e})", flush=True)
        if a.pair_s:
            dd_ = np.stack(ps_d).T.reshape(-1); ww_ = np.stack(ps_w).T.reshape(-1)
            num = np.real(dd_).reshape(32, -1).sum(1); den = np.real(ww_).reshape(32, -1).sum(1)
            dm = num.sum() / den.sum(); jk = np.array([(num.sum() - num[k]) / (den.sum() - den[k]) for k in range(32)])
            de = np.sqrt(31 * np.mean((jk - jk.mean()) ** 2)); Pm = ps_P / den.sum()
            rmax = (a.Lx // 2) + a.Lx * (a.Ly // 2)
            res.update(Dsq=dm, dDsq=de, P_r=Pm.tolist())
            print(f"pair_s: <Delta^2> = {dm:.6f} +- {de:.6f};  P(Lx/2,Ly/2) = {Pm[rmax]:.6f};  P(0) = {Pm[0]:.6f}", flush=True)
        if a.pair:   # jackknife over 32 chain blocks
            nb = 32; cb = pacc.reshape(nb, -1, pacc.shape[1]).sum(1); sb = psacc.reshape(nb, -1).sum(1)
            pm = cb.sum(0) / sb.sum(); jk = np.array([(cb.sum(0) - cb[k]) / (sb.sum() - sb[k]) for k in range(nb)])
            pe = np.sqrt((nb - 1) * np.mean((jk - jk.mean(0)) ** 2, axis=0))
            res["pair"] = {f"{rx},{ry}": [float(pm[k]), float(pe[k])] for k, (rx, ry) in enumerate(pdisp)}
            print("P_d(r): " + "  ".join(f"({rx},{ry}) {pm[k]:.5f}({pe[k]*1e5:.0f})" for k, (rx, ry) in enumerate(pdisp)), flush=True)
            if a.nambu:   # vertex part: jackknife over the same blocks (G(r) and P_d from the same samples)
                gb = gacc.reshape(nb, -1, gacc.shape[1]).sum(1)
                def pv_(cbs, gbs, sbs):
                    Gr = 0.5 * (gbs + np.conj(gbs[[((-(r % a.Lx)) % a.Lx) + a.Lx * ((-(r // a.Lx)) % a.Ly) for r in range(N)]])) / sbs   # G(-r) = G(r)*
                    return cbs / sbs - np.real(vn.pd_GG_from_Gr(Gr, pspec, a.Lx, a.Ly)), Gr
                pv, Grm = pv_(cb.sum(0), gb.sum(0), sb.sum())
                jkv = np.array([pv_(cb.sum(0) - cb[k], gb.sum(0) - gb[k], sb.sum() - sb[k])[0] for k in range(nb)])
                pve = np.sqrt((nb - 1) * np.mean((jkv - jkv.mean(0)) ** 2, axis=0))
                res["pair_vert"] = {f"{rx},{ry}": [float(pv[k]), float(pve[k])] for k, (rx, ry) in enumerate(pdisp)}
                res["G_r"] = [np.real(Grm).tolist(), np.imag(Grm).tolist()]
                print("P_d vertex (P_d - P_d[G G]): " + "  ".join(f"({rx},{ry}) {pv[k]:.5f}({pve[k]*1e5:.0f})" for k, (rx, ry) in enumerate(pdisp)), flush=True)
        if a.h2:   # Var = sum Re(h2 sw)/sum Re(sw) - (sum Re(e sw)/sum Re(sw))^2, jackknife over 32 chain blocks
            e_, h_, w_ = (np.stack(t).T for t in (h2e, h2h, h2w))          # (chains, rounds)
            np.savez_compressed(a.tag + "_h2.npz", e=e_, h2=h_, w=w_)
            nb = 32; ae, ah, aw = (np.real(t).reshape(nb, -1).sum(1) for t in (e_ * w_, h_ * w_, w_))
            var = lambda ae, ah, aw: ah / aw - (ae / aw) ** 2
            Vt = var(ae.sum(), ah.sum(), aw.sum())
            jk = np.array([var(ae.sum() - ae[k], ah.sum() - ah[k], aw.sum() - aw[k]) for k in range(nb)])
            dV = np.sqrt((nb - 1) * np.mean((jk - jk.mean()) ** 2))
            Eh = ae.sum() / aw.sum(); Einf = a.U * a.Nup * a.Ndn / N
            dof = a.Nup + a.Ndn   # varbench Hubbard: DOF = particle number, Einf = U Nup Ndn / N
            res.update(var=Vt, dvar=dV, Einf=Einf, vscore=dof * Vt / (Eh - Einf) ** 2, dvscore=dof * dV / (Eh - Einf) ** 2)
            print(f"energy variance <H^2>-<H>^2 = {Vt:.4f} +- {dV:.4f}  (per site {Vt/N:.5f});  V-score DOF Var/(E-Einf)^2 = {dof*Vt/(Eh-Einf)**2:.5f} +- {dof*dV/(Eh-Einf)**2:.5f}  (DOF {dof}, Einf {Einf:.3f})", flush=True)
        if a.corr:   # jackknife over 32 chain blocks
            nb = 32; cb = cacc.reshape(nb, -1, cacc.shape[1]).sum(1); sb = sacc.reshape(nb, -1).sum(1)
            mean = cb.sum(0) / sb.sum()
            jk = np.array([(cb.sum(0) - cb[k]) / (sb.sum() - sb[k]) for k in range(nb)])
            err = np.sqrt((nb - 1) * np.mean((jk - jk.mean(0)) ** 2, axis=0))
            Nq, Sq, ni, szi = (mean[k * N:(k + 1) * N] for k in range(4)); dNq, dSq, dni, dszi = (err[k * N:(k + 1) * N] for k in range(4))
            res.update(Nq=Nq.tolist(), dNq=dNq.tolist(), Sq=Sq.tolist(), dSq=dSq.tolist(), n_i=ni.tolist(), dn_i=dni.tolist(), sz_i=szi.tolist(), dsz_i=dszi.tolist())
            print(f"n_i: min {ni.min():.4f} max {ni.max():.4f} (err ~{dni.mean():.4f});  Sz_i: min {szi.min():.4f} max {szi.max():.4f}", flush=True)
            for ky in range(a.Ly):
                print(f"qy={ky}*2pi/{a.Ly}  S(q): " + " ".join(f"{Sq[m + a.Lx*ky]:.3f}({dSq[m + a.Lx*ky]*1000:.0f})" for m in range(a.Lx)), flush=True)
            for ky in range(a.Ly):
                print(f"qy={ky}*2pi/{a.Ly}  N(q): " + " ".join(f"{Nq[m + a.Lx*ky]:.3f}({dNq[m + a.Lx*ky]*1000:.0f})" for m in range(a.Lx)), flush=True)
    json.dump(res, open(a.tag + ".json", "w"))


if __name__ == "__main__":
    main()
