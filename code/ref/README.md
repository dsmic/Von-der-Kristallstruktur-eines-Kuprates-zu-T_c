# Small public data files

The raw data of the project are not in the repository. This folder holds what the tutorials need: the plotted numbers and a few trained
states. `code/make_ref.py`, `code/fig_xu.py --collect` and `code/fig_dwelle.py` rebuild them from the raw data. Energies are in units of t unless noted;
an entry `dX` or `drho` is the statistical error of `X` or `rho`.

## Numbers

| File | Contents | Used by |
|---|---|---|
| `ed_4x2.jsonl` | exact diagonalisation, 4×2, U = −4 (`code/ed_ahm.py`) | `tut_dqmc_compare.py` |
| `dqmc_4x2.json` | our DQMC runs of the 4×2 example, key "beta dtau", entries [value, error] | `tut_dqmc_compare.py` |
| `dqmc_n050.json` | DQMC, U = −4, n = 0.5: uniform (`rho_s0`) and transverse (`rho_s`) stiffness against T and L | `fig_dqmc.py`, `fig_steifigkeit.py` |
| `dqmc_stage3.json` | DQMC, U = −4: uniform stiffness [value, error] in x and y at low T, several fillings and lattices | `fig_dqmc.py` |
| `dwave_mc.json` | block-phase Monte Carlo of the d-wave state (`code/dwave_block_mc.py`) | `fig_dqmc.py`, `fig_dwelle.py` |
| `dwelle_fig.json` | T_c and renormalised stiffness curves of `kt_rg_qp.py` | `fig_dwelle.py` |
| `nqs_4x4.json` | NQS example 4×4, 5+5, U = 8: energy, current, training curve (every 5th step) | `fig_nqs.py` |
| `vafqmc_control.json` | attractive 8×8, U = −4, 28+28: E against twist (`tsx` = θ/2π) and pair winding | `fig_vafqmc.py` |
| `xu_fig.json`, `xu_twists.txt` | Xu point: stripe densities, pair correlations, transverse response, energy and local stiffness; the 10 twists of the 12×12 cluster | `fig_xu.py`, `mu_twists.py` |
| `struktur_baender.json` | HgBa₂CuO₄: DFT bands and one-band Wannier functions (window A wrong, B right) along Γ–X–M–Γ, eV relative to E_F | `fig_struktur.py` |
| `feldfaktor.json` | 4×4, 7+7, U = 8, τ = 0.5: K, b and H of the response factor divided by 4N, with 16 jackknife values, for the Xu and Hg hoppings (`fig_feldfaktor.py --collect`) | `fig_feldfaktor.py` |
| `cdmft.json` | cluster DMFT (`code/cdmft_ref.py`): cellular DMFT with 16 and 24 bath orbitals and DCA: stiffness, also at finite field, pair amplitude, self-energies, dependence on the bath fit, convergence and grid tests | `fig_cdmft.py` |

## Trained states (`params/`)

Input for `--init`. The `.pkl` files are Python pickles of a few small numpy arrays (as everywhere: only load pickles from a source you trust).
All commands start in `code/` and are written for one GPU (`JAX_PLATFORMS=cuda`, `--ndev 1`; the VAFQMC program runs on the CPU by default); on a small GPU reduce `--chains` and `--chunk`.
Without a GPU set `JAX_PLATFORMS=cpu` and leave out `--ndev 1` (`--chains` must then be a multiple of 16, the default number of CPU devices; with `--pair` always a multiple of 32): fine for the canonical, the 8×8 and the NQS state; the projected 12×12 states (`xb`, `xsn`, `xsb`) take hours on a CPU at useful statistics.

| File | State | E in our evaluation |
|---|---|---|
| `xc.pkl` | Xu point 12×12, 63+63, U = 8, t′ = −0.2, canonical, no pairing, periodic | −105.76(11) |
| `xcA.pkl` | `xc` after 150 more steps (as long as `xb`): same training as `xb` | −106.26(16) periodic |
| `xc2n_n.pkl` | the same state converted to the Nambu form | −105.65(8) at twist (0.222, 0.062) |
| `xb.pkl` | homogeneous d-wave pairing, projected to 126 electrons | −106.63(25) at twist (0.222, 0.062) |
| `xsn.pkl` | stripe, spin period 12, no pairing | −106.64(6) at twist (0, 0.13) |
| `xsb.pkl` | stripe plus pairing | −106.79(7) at twist (0, 0.13) |
| `a88b.pkl` | attractive 8×8, 28+28, U = −4, s-wave pairing | −166.32(3) (exact AFQMC: −166.479(5)) |
| `ex_A0.mpack` | NQS, 4×4, 5+5, U = 8 | −17.4936(14) (exact: −17.5104) |

`xb` had 150 more training steps than `xc` / `xc2n_n`; compare its energy with `xcA`. Averaged over the 10 twists pairing gains 0.0041(6) per site.
Against the lowest unpaired state we found (parameters of `xb`, pairing removed) the gain is 0.0026(7).

```bash
export JAX_PLATFORMS=cuda
P=ref/params; E="--ndev 1 --f32 --chains 512 --chunk 16 --nsub 4 --burn 100 --every 10 --iters 0 --neval 160"
X="12 12 63 63 8.0 --tp -0.2 --mf 4 --tau 0.5 $E"
python vafqmc_par.py $X --af 0.05 --af0 0.0 --init $P/xc.pkl xc_ev                                   # canonical, no pairing
python mu_twists.py $P/xc2n_n.pkl 12 12 126 < ref/xu_twists.txt                                      # sx sy mu0 gap for every twist
python vafqmc_par.py $X --nambu --mu 0 --init $P/xc2n_n.pkl --tsx 0.222 --tsy 0.062 --pair xn_ev
R="--nambu --nproj 16 --n0 126 --mu_center 0.1 --pair"                                               # pairing: projection to 126 electrons
python vafqmc_par.py $X $R --init $P/xb.pkl --tsx 0.222 --tsy 0.062 xb_ev
python vafqmc_par.py $X $R --stripe 12 --stripe_dir x --init $P/xsb.pkl --tsx 0 --tsy 0.13 xsb_ev    # stripe; without pairing: xsn.pkl
python vafqmc_par.py 8 8 28 28 -4.0 --mf 4 --tau 0.5 $E --nambu --nproj 12 --n0 56 --init $P/a88b.pkl --tsx 0.1 --wind 0,0 a88b_ev
python nqs_sbp.py 4 4 5 5 8 0 nqs_ev --d 16 --layers 2 --heads 2 --cy --ns 2048 --chains 1024 --init $P/ex_A0.mpack --iters 0 --neval 65536 --current
```

`xc2n_n.pkl` contains the mu0 for the twist (0.222, 0.062). For another twist add `--set alpha0:3=MU0` with the third column of the `mu_twists.py`
output. Add `--rho_a` for the local stiffness and `--rho_a --rho_q 1` for the
transverse response.
