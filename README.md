# Von der Kristallstruktur eines Kuprates zu T_c

Autor: D. Schmicker mit Claude

## About

This repository follows a chain of estimates from the crystal structure of a cuprate superconductor to its
transition temperature, using HgBa₂CuO₄₊δ (Hg1201) as the example:

$$T_c = c \cdot \rho_s(0) \cdot t$$

1. **Model:** DFT (Quantum ESPRESSO) and Wannier functions (Wannier90) give the one-band hoppings t, t′, t″ of the
   CuO₂ plane. The interaction is the weakest link: U/t = 8 is a choice guided by published ab initio values; our own
   cRPA (RESPACK) narrows it down only to about 4–9 t (published values: 7.4–9.5) (`hg1201/`).
2. **Ground-state stiffness ρ_s(0)** of the Hubbard model on finite clusters, using neural quantum states (NetKet),
   variational auxiliary-field QMC (VAFQMC, after Sorella, arXiv:2101.07045) and exact diagonalisation for checks.
3. **c = T_KT/ρ_s(0):** how fast the stiffness falls with temperature, from finite-temperature DQMC (SmoQyDQMC) and an
   effective d-wave model.

This is a chain of estimates, not a controlled calculation, and it is work in progress. Status in December 2026:

- For the Hg1201 parameters, the stiffness of the homogeneous state (≈ 0.12 t) turns out to be the Drude weight of a
  metal, about 2.6 times the measured value. We find no sign of superconductivity there, but our calculations cannot rule out
  weak pairing.
- At the nearby parameter point of Xu et al. (Science 2024: U = 8, t′ = −0.2, 1/8 hole doping), VAFQMC on 12×12 finds two
  paired states with almost the same energy: a homogeneous one (0.061 t), with a transverse (Meissner-like) response that
  the unpaired state lacks, and a striped one (0.021 t). Their stiffnesses bracket the value measured on an
  underdoped Hg1201 sample (0.036 t).
- Accuracy check against exact 4×4 results at 1/8 doping: energies are within about 1 %, but the stiffness is 30–60 % too high
  on average. The error on the large clusters is unknown; our stiffness values are rather upper estimates.
- This is not a prediction of T_c. It shows which mechanisms can bring the stiffness into the experimental range; stripes
  have by far the largest effect.

See `notes/weg_hg1201_tc.md` for the whole chain and `notes/ergebnisse_xu_punkt.md` for the numbers.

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

Raw data (about 27 GB) is not included. The numbers behind the tutorial figures and the trained states of the examples are in
`code/ref/` (about 0.1 MB, see `code/ref/README.md`): all `code/fig_*.py` run without the raw data, and the VAFQMC
examples can be evaluated without training first.

## Where to start

- `notes/grundbegriffe.md`: start here if you are new to the field: cuprates, the Hubbard model, orders of magnitude, glossary, reading order
- `notes/README.md`: what to read for which question
- `notes/weg_hg1201_tc.md`: the whole chain in seven pages, with results, dead ends and checks
- `notes/tutorial_struktur.md`: from the crystal structure to t, t′, t″ and U (DFT, Wannier functions, cRPA)
- `notes/tutorial_vafqmc.md`, `notes/tutorial_nqs.md`, `notes/tutorial_dqmc.md`: the three methods, each with an example to reproduce (with PDFs)
- `notes/tutorial_dwelle.md`: from the stiffness to T_c for d-wave pairing (effective model)
- `notes/tutorial_cluster_dmft.md`: cluster DMFT, a fourth and independent method: four sites in a self-consistent bath, stiffness of the d-wave state and how far it can be trusted (two examples of about a minute)
- `notes/tutorial_feldfaktor.md`: a response factor for the stiffness in VAFQMC: smaller errors without new training, with proofs, exact tests and limits.
- `notes/tutorial_schaleneffekt.md`, `notes/tutorial_steifigkeit.md`: shell effects; what the stiffness is, how to measure it, and when it is superfluid

## References and software

`notes/literatur.md` (annotated, with DOIs) and `notes/literatur.bib`. The calculations build on Quantum ESPRESSO,
Wannier90, RESPACK, PseudoDojo, SmoQyDQMC, NetKet, JAX, ITensor and block2; please cite them if you use this work.

## Environment

Python: `code/environment.yml` (JAX, NetKet). DFT: `code/environment_dft.yml`. Julia (DQMC): `code/jl/Project.toml`
and `Manifest.toml`.

## License

MIT, see `LICENSE`.

## Personal note

About 38 years ago, as an exchange student in East Germany (GDR), I worked on LCAO band-structure calculations for the
cuprates. Recently I wondered what had happened in the field since then, and started to look into the progress.

In my opinion, powerful AIs are about to change this kind of research. Some groups keep their source code to themselves;
that is now much less of an obstacle, and perhaps the habit will change, too :) The amount of code and the tests of
published results in this repository, produced within weeks on consumer hardware, would have been impossible only a
year ago, as far as I can tell. Some of the original papers used far more than 500 hours on professional GPUs.

Of course, this repository does not solve the problem of $T_c$ in the cuprates, but I hope it can be of help to others
who work together with AIs. For the same reason, the language of the tutorials should not be a problem: just have them
translated into your preferred language, as you may be using an AI anyway.
