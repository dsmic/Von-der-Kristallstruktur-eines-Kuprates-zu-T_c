# Von der Kristallstruktur eines Kuprates zu T_c

Autor: D. Schmicker mit Claude

## About

This repository follows a chain of estimates from the crystal structure of a cuprate superconductor to its
transition temperature, using HgBa₂CuO₄₊δ (Hg1201) as the example:

$$T_c = c \cdot \rho_s(0) \cdot t$$

1. **Model:** DFT (Quantum ESPRESSO) and Wannier functions (Wannier90) give the one-band hoppings t, t′, t″ of the
   CuO₂ plane; U comes from the literature for now (cGW), our own cRPA is in progress (`hg1201/`).
2. **Ground-state stiffness ρ_s(0)** of the Hubbard model on finite clusters, using neural quantum states (NetKet),
   variational auxiliary-field QMC (VAFQMC, after Sorella, arXiv:2101.07045) and exact diagonalisation for checks.
3. **c = T_KT/ρ_s(0):** how fast the stiffness falls with temperature, from finite-temperature DQMC (SmoQyDQMC) and an
   effective d-wave model.

This is a chain of estimates, not a controlled calculation, and it is work in progress. Status in December 2026:
for the Hg1201 parameters, the stiffness we measure (≈ 0.12 t) turns out to be the Drude weight of a metal, and a BCS
state is not favoured variationally. At the parameter point of Xu et al. (Science 2024: U = 8, t′ = −0.2, 1/8 hole
doping), VAFQMC finds a paired state with a transverse (Meissner-like) response that the unpaired state lacks.
See `notes/ergebnisse_xu_punkt.md`.

## How this was made

Everything runs on consumer hardware: a desktop PC (Intel i9, 24 threads), a GTX 1070 Ti, and consumer GPUs
(RTX 3060 to 5090, TITAN Xp) rented by the hour for the larger runs.

Most of the code, the calculations and the notes were produced by Claude (Anthropic), working as an AI coding agent
under the direction of the author. The author chose the questions, checked the results and made the decisions; these
are logged in `notes/entscheidungen.md`. Treat this as research code. Exact tests exist where possible
(`code/test_*.py`), but nothing has been reviewed by others.

## Language

The notes are in German; the code and its comments are in English. If you continue working on this with an AI
assistant, the language is no obstacle: it reads the German notes and can answer in English.

## Layout

| Path | Contents |
|---|---|
| `code/` | all programs (NQS, VAFQMC, ED, DQMC driver, DMRG, analysis), tests, run scripts (`code/runs/`), cloud GPU tools (`code/vast/`), environments |
| `notes/` | tutorials, results, decisions, open questions, run index, lab journal (`projekt_hg1201.md`) |
| `hg1201/` | DFT, Wannier and cRPA inputs and the fitted hoppings (`hr_params.jsonl`) |

Raw data (about 27 GB) is not included.

## Where to start

- `notes/README.md`: what to read for which question
- `notes/weg_hg1201_tc.md`: the whole chain, with decisions and dead ends
- `notes/tutorial_vafqmc.md`, `notes/tutorial_schaleneffekt.md`, `notes/tutorial_steifigkeit_hg1201.md`: tutorials (with PDFs)

## Environment

Python: `code/environment.yml` (JAX, NetKet). DFT: `code/environment_dft.yml`. Julia (DQMC): `code/jl/Project.toml`
and `Manifest.toml`.

## License

MIT, see `LICENSE`.
