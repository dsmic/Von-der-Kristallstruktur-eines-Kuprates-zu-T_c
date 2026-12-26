# Literatur und Software

Zentrale Liste zu allen Tutorials und Notizen, Stand 25.12.2026. BibTeX: [literatur.bib](literatur.bib). Titel, Autoren, Zeitschrift und DOI sind am 22.12. bei Crossref bzw. arXiv abgefragt,
nicht aus dem Gedächtnis geschrieben (Ausnahme: JAX, Flax und Optax nach den Angaben der Projekte). **Geprüft sind damit die Angaben, nicht dass wir jede Arbeit gelesen haben.** Was gelesen wurde und mit welchem Ergebnis, steht in
[literatur_und_plan.md](literatur_und_plan.md), [literatur_hubbard_sc_benchmarks.md](literatur_hubbard_sc_benchmarks.md) und [review_struktur_tc.md](review_struktur_tc.md), Abschnitt 8.

## Software

- P. Giannozzi, S. Baroni, N. Bonini et al., *QUANTUM ESPRESSO: a modular and open-source software project for quantum simulations of materials*, [J. Phys.: Condens. Matter 21, 395502 (2009)](https://doi.org/10.1088/0953-8984/21/39/395502) — Quantum ESPRESSO, unsere DFT-Rechnungen (Version 7.6; für cRPA 6.6). Bitte beide Arbeiten zitieren
- P. Giannozzi, O. Andreussi, T. Brumme et al., *Advanced capabilities for materials modelling with Quantum ESPRESSO*, [J. Phys.: Condens. Matter 29, 465901 (2017)](https://doi.org/10.1088/1361-648x/aa8f79)
- G. Pizzi, V. Vitale, R. Arita et al., *Wannier90 as a community code: new features and applications*, [J. Phys.: Condens. Matter 32, 165902 (2020)](https://doi.org/10.1088/1361-648x/ab51ff) — Wannier90 (4.0.3; für cRPA 3.1)
- M. J. van Setten, M. Giantomassi, E. Bousquet et al., *The PseudoDojo: Training and grading a 85 element optimized norm-conserving pseudopotential table*, [Comput. Phys. Commun. 226, 39 (2018)](https://doi.org/10.1016/j.cpc.2018.01.012) — Pseudopotentiale (NC SR v0.4, PBE, standard)
- D. R. Hamann, *Optimized norm-conserving Vanderbilt pseudopotentials*, [Phys. Rev. B 88, 085117 (2013)](https://doi.org/10.1103/physrevb.88.085117) — Erzeugung dieser Pseudopotentiale (ONCVPSP)
- K. Nakamura, Y. Yoshimoto, Y. Nomura et al., *RESPACK: An ab initio tool for derivation of effective low-energy model of material*, [Comput. Phys. Commun. 261, 107781 (2021)](https://doi.org/10.1016/j.cpc.2020.107781) — RESPACK, unser cRPA
- B. Cohen-Stead, S. M. Costa, J. Neuhaus et al., *SmoQyDQMC.jl: A flexible implementation of determinant quantum Monte Carlo for Hubbard and electron-phonon interactions*, [SciPost Phys. Codebases 29 (2024)](https://doi.org/10.21468/scipostphyscodeb.29) — SmoQyDQMC, alle DQMC-Rechnungen
- F. Vicentini, D. Hofmann, A. Szabó et al., *NetKet 3: Machine Learning Toolbox for Many-Body Quantum Systems*, [SciPost Phys. Codebases 7 (2022)](https://doi.org/10.21468/scipostphyscodeb.7) — NetKet, NQS und ein Teil der ED
- M. Fishman, S. White, E. M. Stoudenmire, *The ITensor Software Library for Tensor Network Calculations*, [SciPost Phys. Codebases 4 (2022)](https://doi.org/10.21468/scipostphyscodeb.4) — ITensor, DMRG
- H. Zhai, H. R. Larsson, S. Lee et al., *Block2: A comprehensive open source framework to develop and apply state-of-the-art DMRG algorithms in electronic structure and beyond*, [J. Chem. Phys. 159, 234801 (2023)](https://doi.org/10.1063/5.0180424) — block2, DMRG-Vergleichsläufe
- J. Bradbury, R. Frostig, P. Hawkins et al., *JAX: composable transformations of Python+NumPy programs* (2018), [github.com/jax-ml/jax](https://github.com/jax-ml/jax) — Grundlage von VAFQMC und NQS (0.8.0)
- J. Heek, A. Levskaya, A. Oliver et al., *Flax: A neural network library and ecosystem for JAX*, [github.com/google/flax](https://github.com/google/flax) — Netze der NQS
- DeepMind, *Optax* (DeepMind JAX Ecosystem), [github.com/google-deepmind/optax](https://github.com/google-deepmind/optax) — Optimierer

## Von der Struktur zum Modell

- O. Chmaissem, Q. Huang, S. N. Putilin et al., *Neutron powder diffraction study of the crystal structures of HgBa2CuO4+δ and HgBaO2*, [Physica C 212, 259 (1993)](https://doi.org/10.1016/0921-4534%2893%2990587-g) — verwendete Kristallstruktur von Hg1201
- P. Hohenberg, W. Kohn, *Inhomogeneous Electron Gas*, [Phys. Rev. 136, B864 (1964)](https://doi.org/10.1103/PhysRev.136.B864) — Grundlage der Dichtefunktionaltheorie
- J. P. Perdew, K. Burke, M. Ernzerhof, *Generalized Gradient Approximation Made Simple*, [Phys. Rev. Lett. 77, 3865 (1996)](https://doi.org/10.1103/physrevlett.77.3865) — Austausch-Korrelations-Funktional
- N. Marzari, D. Vanderbilt, A. De Vita, M. C. Payne, *Thermal Contraction and Disordering of the Al(110) Surface*, [Phys. Rev. Lett. 82, 3296 (1999)](https://doi.org/10.1103/physrevlett.82.3296) — Verschmierung der Besetzung
- N. Marzari, D. Vanderbilt, *Maximally localized generalized Wannier functions for composite energy bands*, [Phys. Rev. B 56, 12847 (1997)](https://doi.org/10.1103/physrevb.56.12847) — maximal lokalisierte Wannier-Funktionen
- I. Souza, N. Marzari, D. Vanderbilt, *Maximally localized Wannier functions for entangled energy bands*, [Phys. Rev. B 65, 035109 (2001)](https://doi.org/10.1103/physrevb.65.035109) — Fenster für verschränkte Bänder
- F. Aryasetiawan, M. Imada, A. Georges et al., *Frequency-dependent local interactions and low-energy effective models from electronic structure calculations*, [Phys. Rev. B 70, 195104 (2004)](https://doi.org/10.1103/physrevb.70.195104) — Idee des cRPA
- M. Hirayama, Y. Yamaji, T. Misawa, M. Imada, *Ab initio effective Hamiltonians for cuprate superconductors*, [Phys. Rev. B 98, 134501 (2018)](https://doi.org/10.1103/PhysRevB.98.134501), [arXiv:1708.07498](https://arxiv.org/abs/1708.07498) — Vergleichswerte GWA und cGW für $t$, $t'$, $U$
- T. Ohgoe, M. Hirayama, T. Misawa et al., *Ab Initio Study on Superconductivity and Inhomogeneity in Hg-based Cuprate Superconductor*, [Phys. Rev. B 101, 045124 (2020)](https://doi.org/10.1103/PhysRevB.101.045124), [arXiv:1902.00122](https://arxiv.org/abs/1902.00122) — MACE-Modell für Hg1201
- J.-B. Morée, M. Hirayama, M. T. Schmid et al., *Ab initio low-energy effective Hamiltonians for high-temperature superconducting cuprates Bi2Sr2CuO6, Bi2Sr2CaCu2O8, HgBa2CuO4 and CaCuO2*, [Phys. Rev. B 106, 235150 (2022)](https://doi.org/10.1103/PhysRevB.106.235150), [arXiv:2206.01510](https://arxiv.org/abs/2206.01510) — neuere ab initio Modelle
- M. T. Schmid, J.-B. Morée, R. Kaneko et al., *Superconductivity studied by solving ab initio low-energy effective Hamiltonians for carrier doped CaCuO2, Bi2Sr2CuO6, Bi2Sr2CaCu2O8, and HgBa2CuO4*, [Phys. Rev. X 13, 041036 (2023)](https://doi.org/10.1103/PhysRevX.13.041036), [arXiv:2303.06672](https://arxiv.org/abs/2303.06672) — ab initio Modelle gelöst; $T_c$ gegen Paaramplitude
- H. Sakakibara, H. Usui, K. Kuroki et al., *Two-Orbital Model Explains the Higher Transition Temperature of the Single-Layer Hg-Cuprate Superconductor Compared to That of the La-Cuprate Superconductor*, [Phys. Rev. Lett. 105, 057003 (2010)](https://doi.org/10.1103/physrevlett.105.057003) — Rolle von $d_{z^2}$: Hg1201 gegen La$_2$CuO$_4$
- E. Pavarini, I. Dasgupta, T. Saha-Dasgupta et al., *Band-structure trend in hole-doped cuprates and correlation with Tcmax*, [Phys. Rev. Lett. 87, 047003 (2001)](https://doi.org/10.1103/PhysRevLett.87.047003), [arXiv:cond-mat/0012051](https://arxiv.org/abs/cond-mat/0012051) — $t'$ und $T_c$ über viele Kuprate
- M. Schüler, M. Rösner, T. O. Wehling et al., *Optimal Hubbard models for materials with nonlocal Coulomb interactions: graphene, silicene and benzene*, [Phys. Rev. Lett. 111, 036601 (2013)](https://doi.org/10.1103/PhysRevLett.111.036601), [arXiv:1302.1437](https://arxiv.org/abs/1302.1437) — Nachbarwechselwirkung als effektives $U$

## VAFQMC

- S. Sorella, *The phase diagram of the Hubbard model by Variational Auxiliary Field quantum Monte Carlo*, [arXiv:2101.07045](https://arxiv.org/abs/2101.07045) (2021) — die Methode, nach der unser VAFQMC gebaut ist; Energien 16×16
- S. Sorella, *Systematically improvable mean-field variational ansatz for strongly correlated systems: Application to the Hubbard model*, [Phys. Rev. B 107, 115133 (2023)](https://doi.org/10.1103/physrevb.107.115133) — VAFQMC für das Hubbard-Modell, spätere Arbeit
- R. Levy, M. A. Morales, S. Zhang, *Automatic order detection and restoration through systematically improvable variational wave functions*, [Phys. Rev. Research 6, 013237 (2024)](https://doi.org/10.1103/physrevresearch.6.013237) — verwandter Ansatz, Vergleich 8×8
- S. Sorella, *Green Function Monte Carlo with Stochastic Reconfiguration*, [Phys. Rev. Lett. 80, 4558 (1998)](https://doi.org/10.1103/physrevlett.80.4558) — stochastische Rekonfiguration
- J. E. Hirsch, *Discrete Hubbard-Stratonovich transformation for fermion lattice models*, [Phys. Rev. B 28, 4059 (1983)](https://doi.org/10.1103/physrevb.28.4059) — diskrete Hilfsfelder
- C. Lin, F. H. Zong, D. M. Ceperley, *Twist-averaged boundary conditions in continuum quantum Monte Carlo algorithms*, [Phys. Rev. E 64, 016702 (2001)](https://doi.org/10.1103/physreve.64.016702) — Twist-Mittelung
- H. Shang, J. Yang, *Multi-reference variational states resolve stripe selection and local d-wave pairing in the Hubbard model*, [arXiv:2611.16430](https://arxiv.org/abs/2611.16430) (2026) — VAFQMC mit mehreren Referenzen: Streifen

## Neuronale Quantenzustände

- G. Carleo, M. Troyer, *Solving the quantum many-body problem with artificial neural networks*, [Science 355, 602 (2017)](https://doi.org/10.1126/science.aag2302) — Ursprung der Methode
- R. Rende, L. L. Viteritti, A. Georges, *Superconductivity in the t-t′ Hubbard Model from Symmetry-Preserving Neural-Network Quantum States*, [arXiv:2608.12465](https://arxiv.org/abs/2608.12465) (2026) — Vorbild unseres Ansatzes (SBP); Vergleich am Xu-Punkt
- A. Chen, M. Heyl, *Empowering deep neural quantum states through efficient optimization*, [Nat. Phys. 20, 1476 (2024)](https://doi.org/10.1038/s41567-024-02566-1) — MinSR
- R. Rende, L. L. Viteritti, L. Bardone et al., *A simple linear algebra identity to optimize large-scale neural network quantum states*, [Commun. Phys. 7, 260 (2024)](https://doi.org/10.1038/s42005-024-01732-4) — dieselbe Umformung, linearer Aufwand in der Parameterzahl
- C. Roth, A. Chen, A. Sengupta, A. Georges, *Superconductivity in the two-dimensional Hubbard model revealed by neural quantum states*, [arXiv:2511.07566](https://arxiv.org/abs/2511.07566) (2025) — Roth-Punkt $U=4$, bei uns als Schaleneffekt gelesen
- L. L. Viteritti, R. Rende, C. Roth et al., *Beyond Variational Bias: Resolving Intertwined Orders in the Hubbard Model*, [arXiv:2604.21978](https://arxiv.org/abs/2604.21978) (2026) — Streifen gegen Paarung, Einfluss des Ansatzes
- Y. Gu, W. Li, H. Lin et al., *Solving the Hubbard model with Neural Quantum States*, [arXiv:2507.02644](https://arxiv.org/abs/2507.02644) (2025) — weiteres NQS für das Hubbard-Modell
- D. Wu, R. Rossi, F. Vicentini et al., *Variational Benchmarks for Quantum Many-Body Problems*, [Science 386, 296 (2024)](https://doi.org/10.1126/science.adg9774), [arXiv:2302.04919](https://arxiv.org/abs/2302.04919) — varbench: Referenzenergien, V-Score

## DQMC und Kosterlitz–Thouless-Übergang

- R. Blankenbecler, D. J. Scalapino, R. L. Sugar, *Monte Carlo calculations of coupled boson-fermion systems. I*, [Phys. Rev. D 24, 2278 (1981)](https://doi.org/10.1103/physrevd.24.2278) — DQMC
- J. E. Hirsch, *Two-dimensional Hubbard model: Numerical simulation study*, [Phys. Rev. B 31, 4403 (1985)](https://doi.org/10.1103/physrevb.31.4403) — DQMC für das Hubbard-Modell
- J. M. Kosterlitz, D. J. Thouless, *Ordering, metastability and phase transitions in two-dimensional systems*, [J. Phys. C 6, 1181 (1973)](https://doi.org/10.1088/0022-3719/6/7/010) — der Übergang
- D. R. Nelson, J. M. Kosterlitz, *Universal Jump in the Superfluid Density of Two-Dimensional Superfluids*, [Phys. Rev. Lett. 39, 1201 (1977)](https://doi.org/10.1103/physrevlett.39.1201) — universeller Sprung $2T/\pi$
- H. Weber, P. Minnhagen, *Monte Carlo determination of the critical temperature for the two-dimensional XY model*, [Phys. Rev. B 37, 5986 (1988)](https://doi.org/10.1103/physrevb.37.5986) — Größenkorrektur am Übergang
- M. Hasenbusch, *The two-dimensional XY model at the transition temperature: a high-precision Monte Carlo study*, [J. Phys. A 38, 5869 (2005)](https://doi.org/10.1088/0305-4470/38/26/003) — klassisches XY-Modell, $T_c=0.893$
- R. T. Scalettar, E. Y. Loh, J. E. Gubernatis et al., *Phase diagram of the two-dimensional negative-U Hubbard model*, [Phys. Rev. Lett. 62, 1407 (1989)](https://doi.org/10.1103/physrevlett.62.1407) — attraktives Modell, erste Phasendiagramme
- A. Moreo, D. J. Scalapino, *Two-dimensional negative-U Hubbard model*, [Phys. Rev. Lett. 66, 946 (1991)](https://doi.org/10.1103/physrevlett.66.946) — wie zuvor
- T. Paiva, R. R. dos Santos, R. T. Scalettar, P. J. H. Denteneer, *Critical temperature for the two-dimensional attractive Hubbard Model*, [Phys. Rev. B 69, 184501 (2004)](https://doi.org/10.1103/PhysRevB.69.184501), [arXiv:cond-mat/0403397](https://arxiv.org/abs/cond-mat/0403397) — $T_c$ des attraktiven Modells
- R. A. Fontenele, N. C. Costa, R. R. dos Santos, T. Paiva, *Two-dimensional attractive Hubbard model and the BCS-BEC crossover*, [Phys. Rev. B 105, 184502 (2022)](https://doi.org/10.1103/physrevb.105.184502), [arXiv:2201.02156](https://arxiv.org/abs/2201.02156) — $T_c$ des attraktiven Modells, unsere Vergleichstabelle
- Y.-Y. He, *Condensate Fraction Scaling and Berezinskii-Kosterlitz-Thouless Transition of Superconductivity and Superfluidity*, [Chin. Phys. Lett. 43, 080703 (2026)](https://doi.org/10.1088/0256-307X/43/8/080703), [arXiv:2505.17411](https://arxiv.org/abs/2505.17411) — $T_c$ des attraktiven Modells, bis 64×64
- H. Du, Q. Sun, Z. Xie, Y.-Y. He, *Pairing order and condensate fraction across the BCS-BEC crossover in the two-dimensional attractive Hubbard model*, [arXiv:2610.06319](https://arxiv.org/abs/2610.06319) (2026) — Grundzustand des attraktiven Modells

## Cluster-DMFT

- W. Metzner, D. Vollhardt, *Correlated Lattice Fermions in $d=\infty$ Dimensions*, [Phys. Rev. Lett. 62, 324 (1989)](https://doi.org/10.1103/PhysRevLett.62.324) — unendlich viele Nachbarn: die Selbstenergie wird lokal
- A. Georges, G. Kotliar, *Hubbard model in infinite dimensions*, [Phys. Rev. B 45, 6479 (1992)](https://doi.org/10.1103/physrevb.45.6479) — Abbildung auf ein Störstellenproblem
- A. Georges, G. Kotliar, W. Krauth, M. J. Rozenberg, *Dynamical mean-field theory of strongly correlated fermion systems and the limit of infinite dimensions*, [Rev. Mod. Phys. 68, 13 (1996)](https://doi.org/10.1103/revmodphys.68.13) — Standardübersicht zur DMFT
- R. Bulla, *Zero Temperature Metal-Insulator Transition in the Infinite-Dimensional Hubbard Model*, [Phys. Rev. Lett. 83, 136 (1999)](https://doi.org/10.1103/physrevlett.83.136) — $U_c$ des Mott-Übergangs, Vergleichswert des ersten Beispiels
- A. I. Lichtenstein, M. I. Katsnelson, *Antiferromagnetism and d-wave superconductivity in cuprates: A cluster dynamical mean-field theory*, [Phys. Rev. B 62, R9283 (2000)](https://doi.org/10.1103/physrevb.62.r9283) — d-Welle auf 2×2
- G. Kotliar, S. Y. Savrasov, G. Pálsson, G. Biroli, *Cellular Dynamical Mean Field Approach to Strongly Correlated Systems*, [Phys. Rev. Lett. 87, 186401 (2001)](https://doi.org/10.1103/physrevlett.87.186401) — Cellular DMFT, unsere Bauart
- T. Maier, M. Jarrell, T. Pruschke, M. H. Hettler, *Quantum cluster theories*, [Rev. Mod. Phys. 77, 1027 (2005)](https://doi.org/10.1103/revmodphys.77.1027) — Übersicht über Cluster-Methoden
- M. Caffarel, W. Krauth, *Exact diagonalization approach to correlated fermions in infinite dimensions: Mott transition and superconductivity*, [Phys. Rev. Lett. 72, 1545 (1994)](https://doi.org/10.1103/physrevlett.72.1545) — exakte Diagonalisierung mit angepasstem Bad, unser Löser
- E. Gull, A. J. Millis, A. I. Lichtenstein et al., *Continuous-time Monte Carlo methods for quantum impurity models*, [Rev. Mod. Phys. 83, 349 (2011)](https://doi.org/10.1103/revmodphys.83.349) — Übersicht über Monte-Carlo-Löser
- D. G. Anderson, *Iterative Procedures for Nonlinear Integral Equations*, [J. ACM 12, 547 (1965)](https://doi.org/10.1145/321296.321305) — Anderson-Mischung
- S. S. Kancharla, B. Kyung, D. Sénéchal et al., *Anomalous superconductivity and its competition with antiferromagnetism in doped Mott insulators*, [Phys. Rev. B 77, 184516 (2008)](https://doi.org/10.1103/physrevb.77.184516) — d-Welle und Antiferromagnetismus auf 2×2
- O. Simard, C.-D. Hébert, A. Foley et al., *Superfluid stiffness in cuprates: Effect of Mott transition and phase competition*, [Phys. Rev. B 100, 094506 (2019)](https://doi.org/10.1103/physrevb.100.094506) — Steifigkeit in der Cluster-DMFT
- K. Haule, G. Kotliar, *Strongly correlated superconductivity: A plaquette dynamical mean-field theory study*, [Phys. Rev. B 76, 104509 (2007)](https://doi.org/10.1103/physrevb.76.104509) — Cellular DMFT und DCA auf 2×2, qualitativ gleich
- A. Isidori, M. Capone, *Cluster dynamical mean-field methods for d-wave superconductors: Role of geometry*, [Phys. Rev. B 79, 115138 (2009)](https://doi.org/10.1103/physrevb.79.115138), [arXiv:0812.4526](https://arxiv.org/abs/0812.4526) — Genauigkeit von Cellular DMFT und DCA je nach Form und Größe des Clusters
- Y. Wang, J. Wang, P. Törmä, K. Haule, *Superfluid Stiffness and the BKT Transition Temperature in Models for Cuprate Superconductors*, [arXiv:2611.39040](https://arxiv.org/abs/2611.39040) (2026) — Steifigkeit mit 2×2-Cluster-DMFT; Vergleichswerte aus Abb. 1 abgelesen

## Steifigkeit und Supraleitung

- W. Kohn, *Theory of the Insulating State*, [Phys. Rev. 133, A171 (1964)](https://doi.org/10.1103/physrev.133.a171) — Drude-Gewicht aus dem Twist
- D. J. Scalapino, S. R. White, S. Zhang, *Insulator, metal, or superconductor: The criteria*, [Phys. Rev. B 47, 7995 (1993)](https://doi.org/10.1103/physrevb.47.7995) — Drude-Gewicht gegen superfluide Steifigkeit, transversaler Test
- N. Byers, C. N. Yang, *Theoretical Considerations Concerning Quantized Magnetic Flux in Superconducting Cylinders*, [Phys. Rev. Lett. 7, 46 (1961)](https://doi.org/10.1103/physrevlett.7.46) — Flussquantisierung $h/2e$
- B. Hetényi, *Drude weight, Meissner weight, rotational inertia of bosonic superfluids: how are they distinguished?*, [J. Phys. Soc. Jpn. 83, 034711 (2014)](https://doi.org/10.7566/JPSJ.83.034711), [arXiv:1310.4144](https://arxiv.org/abs/1310.4144) — Drude- und Meißner-Gewicht
- V. J. Emery, S. A. Kivelson, *Importance of phase fluctuations in superconductors with small superfluid density*, [Nature 374, 434 (1995)](https://doi.org/10.1038/374434a0) — $T_c$ aus Phasenschwankungen: die Grundidee der Kette
- Y. J. Uemura, G. M. Luke, B. J. Sternlieb et al., *Universal correlations between Tc and ns/m (carrier density over effective mass) in high-Tc cuprate superconductors*, [Phys. Rev. Lett. 62, 2317 (1989)](https://doi.org/10.1103/physrevlett.62.2317) — $T_c$ gegen Steifigkeit über viele Materialien
- C. C. Homes, S. V. Dordevic, M. Strongin et al., *A universal scaling relation in high-temperature superconductors*, [Nature 430, 539 (2004)](https://doi.org/10.1038/nature02673) — Steifigkeit, $T_c$ und Leitfähigkeit
- P. A. Lee, X.-G. Wen, *Unusual Superconducting State of Underdoped Cuprates*, [Phys. Rev. Lett. 78, 4111 (1997)](https://doi.org/10.1103/physrevlett.78.4111) — Abbau der Steifigkeit durch Knoten
- T. Eckl, D. J. Scalapino, E. Arrigoni, W. Hanke, *Pair phase fluctuations and the pseudogap*, [Phys. Rev. B 66, 140510 (2002)](https://doi.org/10.1103/physrevb.66.140510) — Phasen-Quasiteilchen-Modell, Vorbild für $c_d$
- M. Mayr, G. Alvarez, C. Şen, E. Dagotto, *Phase fluctuations in strongly coupled d-wave superconductors*, [Phys. Rev. Lett. 94, 217001 (2005)](https://doi.org/10.1103/physrevlett.94.217001) — wie zuvor
- Y.-W. Zhong, T. Li, Q. Han, *Monte Carlo study of thermal fluctuations and Fermi-arc formation in d-wave superconductors*, [Phys. Rev. B 84, 024522 (2011)](https://doi.org/10.1103/physrevb.84.024522) — wie zuvor

## Antwort auf ein Feld und Ausreißer (Feldfaktor)

- S. Tamura, H. Yokoyama, *Drude and Superconducting Weights and Mott Transitions in Variation Theory*, [J. Phys. Soc. Jpn. 84, 064707 (2015)](https://doi.org/10.7566/JPSJ.84.064707), [arXiv:1502.04799](https://arxiv.org/abs/1502.04799) — Parameter, die nur im Feld wirken
- A. J. Millis, S. N. Coppersmith, *Variational wave functions and the Mott transition*, [Phys. Rev. B 43, 13770 (1991)](https://doi.org/10.1103/PhysRevB.43.13770) — falsches Drude-Gewicht einfacher Ansätze
- A. Paramekanti, N. Trivedi, M. Randeria, *Upper bounds on the superfluid stiffness of disordered systems*, [Phys. Rev. B 57, 11639 (1998)](https://doi.org/10.1103/PhysRevB.57.11639) — starre Schranke
- R. Gaudoin, J. M. Pitarke, *Efficient method for the quantum Monte Carlo evaluation of the static density response function of a many-electron system*, [Phys. Rev. B 81, 245116 (2010)](https://doi.org/10.1103/PhysRevB.81.245116), [arXiv:0907.0879](https://arxiv.org/abs/0907.0879) — Antwort aus Stichproben ohne Feld
- B. Mussard, E. Coccia, R. Assaraf et al., *Time-Dependent Linear-Response Variational Monte Carlo*, [Adv. Quantum Chem., 255 (2018)](https://doi.org/10.1016/bs.aiq.2017.05.005), [arXiv:1705.09813](https://arxiv.org/abs/1705.09813) — wie zuvor
- N. S. Blunt, A. Alavi, G. H. Booth, *Krylov-Projected Quantum Monte Carlo Method*, [Phys. Rev. Lett. 115, 050603 (2015)](https://doi.org/10.1103/PhysRevLett.115.050603), [arXiv:1409.2420](https://arxiv.org/abs/1409.2420) — Projektionsschritte als Raum
- E. A. Hylleraas, *Über den Grundterm der Zweielektronenprobleme von H⁻, He, Li⁺, Be⁺⁺ usw.*, [Z. Phys. 65, 209 (1930)](https://doi.org/10.1007/bf01397032) — Variationsprinzip zweiter Ordnung
- J. R. Trail, *Heavy-tailed random error in quantum Monte Carlo*, [Phys. Rev. E 77, 016703 (2008)](https://doi.org/10.1103/PhysRevE.77.016703) — Ausreißer
- H. Shi, S. Zhang, *Infinite variance in fermion quantum Monte Carlo calculations*, [Phys. Rev. E 93, 033303 (2016)](https://doi.org/10.1103/PhysRevE.93.033303) — wie zuvor
- Z.-Q. Wan, S. Zhang, *Addressing the infinite variance problem in fermionic Monte Carlo simulations: Retrospective error remediation and the exact bridge link method*, [Phys. Rev. E 112, 065309 (2025)](https://doi.org/10.1103/s4zw-qt8f) — Abhilfe und nachträgliche Fehlerbalken

## Messungen an Hg1201

- A. M. Mounce, S. Oh, J. A. Lee et al., *Absence of static orbital current magnetism at the apical oxygen site in HgBa2CuO4+δ from NMR*, [Phys. Rev. Lett. 111, 187003 (2013)](https://doi.org/10.1103/PhysRevLett.111.187003), [arXiv:1304.6415](https://arxiv.org/abs/1304.6415) — Eindringtiefe einer unterdotierten Probe mit $T_c$ = 74 K (NMR)
- C. Panagopoulos, B. D. Rainford, J. R. Cooper et al., *Effects of carrier concentration on the superfluid density of high-Tc cuprates*, [Phys. Rev. B 60, 14617 (1999)](https://doi.org/10.1103/PhysRevB.60.14617), [arXiv:cond-mat/9903117](https://arxiv.org/abs/cond-mat/9903117) — Eindringtiefe gegen Dotierung (μSR)
- C. Panagopoulos, T. Xiang, W. Anakool et al., *Superfluid response in monolayer high-Tc cuprates*, [Phys. Rev. B 67, 220502 (2003)](https://doi.org/10.1103/PhysRevB.67.220502), [arXiv:cond-mat/0304043](https://arxiv.org/abs/cond-mat/0304043) — superfluide Antwort
- I. M. Vishik, N. Barišić, M. K. Chan et al., *Angle-resolved photoemission spectroscopy study of HgBa2CuO4+δ*, [Phys. Rev. B 89, 195141 (2014)](https://doi.org/10.1103/physrevb.89.195141) — Lücke 39 meV (ARPES)
- E. van Heumen, R. Lortz, A. B. Kuzmenko et al., *Optical and thermodynamic properties of the high-temperature superconductor HgBa2CuO4+delta*, [Phys. Rev. B 75, 054522 (2007)](https://doi.org/10.1103/PhysRevB.75.054522), [arXiv:cond-mat/0610538](https://arxiv.org/abs/cond-mat/0610538) — Drude- und superfluides Gewicht (Optik)
- G. Villard, A. Daignere, D. Pelloquin, A. Maignan, *Effect of underdoping on the superconductivity of (Hg,Cu)Ba2CuO4+δ "1201" single crystals*, [Physica C 314, 196 (1999)](https://doi.org/10.1016/s0921-4534(99)00179-3) — Eindringtiefe 162 nm; nicht gelesen, Wert zitiert nach Eley et al.
- S. Eley, R. Willa, M. K. Chan et al., *Vortex phases and glassy dynamics in the highly anisotropic superconductor HgBa2CuO4+δ*, [arXiv:1909.01618](https://arxiv.org/abs/1909.01618) (2019) — zitiert $\lambda_{ab}$ von Villard et al. für optimale Dotierung
- B. Nachumi et al., *A comparison of μSR and thermopower in Hg 1:2:0:1 high-Tc cuprates*, [Hyperfine Interactions 105, 119 (1997)](https://doi.org/10.1023/a:1012622514743) — μSR an Pulver, auch optimal dotiert; nicht gelesen, Daten aus Abb. 1b von Panagopoulos et al. 1999
- A. Comanac, L. de Medici, M. Capone, A. J. Millis, *Optical conductivity and the correlation strength of high temperature copper-oxide superconductors*, [Nat. Phys. 4, 287 (2008)](https://doi.org/10.1038/nphys883), [arXiv:0712.2392](https://arxiv.org/abs/0712.2392) — Spektralgewicht und Korrelationsstärke
- W. S. Lee, T. Yoshida, W. Meevasana et al., *Study of HgBa2CuO4+δ by Angle-Resolved Photoemission Spectroscopy*, [arXiv:cond-mat/0606347](https://arxiv.org/abs/cond-mat/0606347) (2006) — Fermi-Linie, Schnittpunkt auf der Diagonalen

**Ladungs- und Spinordnung**

- W. Tabis, B. Yu, I. Bialo et al., *Synchrotron x-ray scattering study of charge-density-wave order in HgBa2CuO4+δ*, [Phys. Rev. B 96, 134510 (2017)](https://doi.org/10.1103/PhysRevB.96.134510), [arXiv:1702.03348](https://arxiv.org/abs/1702.03348) — Reichweite 5–8 Gitterplätze, kein Signal bei $T_c=94$ K
- M. K. Chan, C. J. Dorow, L. Mangin-Thro et al., *Commensurate antiferromagnetic excitations as a signature of the pseudogap in the tetragonal high-Tc cuprate HgBa2CuO4+δ*, [Nat. Commun. 7, 10819 (2016)](https://doi.org/10.1038/ncomms10819), [arXiv:1402.4517](https://arxiv.org/abs/1402.4517) — Spinanregungen mit Lücke, ohne Streifenmuster
- J. A. Lee, Y. Xin, W. P. Halperin et al., *Coherent Charge and Spin Density Waves in Underdoped HgBa2CuO4+δ*, [New J. Phys. 19, 033024 (2017)](https://doi.org/10.1088/1367-2630/aa6277), [arXiv:1603.08839](https://arxiv.org/abs/1603.08839) — NMR, gemeinsame statische Ladungs- und Spinwelle
- M. Hücker, M. v. Zimmermann, G. D. Gu et al., *Stripe order in superconducting La2-xBaxCuO4 for 0.095 ≤ x ≤ 0.155*, [Phys. Rev. B 83, 104506 (2011)](https://doi.org/10.1103/PhysRevB.83.104506), [arXiv:1005.5191](https://arxiv.org/abs/1005.5191) — zum Vergleich ein Kuprat mit festen Streifen

## Streifen und Supraleitung im Hubbard-Modell

- H. Xu, C.-M. Chung, M. Qin et al., *Coexistence of superconductivity with partially filled stripes in the Hubbard model*, [Science 384, eadh7691 (2024)](https://doi.org/10.1126/science.adh7691), [arXiv:2303.08376](https://arxiv.org/abs/2303.08376) — **der Xu-Punkt**: Supraleitung mit teilgefüllten Streifen
- M. Qin, C.-M. Chung, H. Shi et al., *Absence of superconductivity in the pure two-dimensional Hubbard model*, [Phys. Rev. X 10, 031016 (2020)](https://doi.org/10.1103/PhysRevX.10.031016), [arXiv:1910.08931](https://arxiv.org/abs/1910.08931) — keine Supraleitung bei $t'=0$
- B.-X. Zheng, C.-M. Chung, P. Corboz et al., *Stripe order in the underdoped region of the two-dimensional Hubbard model*, [Science 358, 1155 (2017)](https://doi.org/10.1126/science.aam7127), [arXiv:1701.00054](https://arxiv.org/abs/1701.00054) — Streifen bei $t'=0$
- A. Chen, R. Chi, J. Gray et al., *Extreme competition between stripes and superconductivity in the hole-doped Hubbard model*, [arXiv:2610.30321](https://arxiv.org/abs/2610.30321) (2026) — knapper Wettbewerb beider Zustände
- X. Liang, *Probing d-wave pairing in the t-t′-U Hubbard model with tensor-backflow wave functions*, [arXiv:2609.22618](https://arxiv.org/abs/2609.22618) (2026) — d-Wellen-Paarung mit $t'$
- H.-C. Jiang, T. P. Devereaux, *Superconductivity in the Hubbard model and its interplay with charge stripes and next-nearest hopping t'*, [Science 365, 1424 (2019)](https://doi.org/10.1126/science.aal5304), [arXiv:1806.01465](https://arxiv.org/abs/1806.01465) — Zylinder der Breite 4
- C.-M. Chung, M. Qin, S. Zhang et al., *Plaquette versus ordinary d-wave pairing in the t′-Hubbard model on a width 4 cylinder*, [Phys. Rev. B 102, 041106 (2020)](https://doi.org/10.1103/PhysRevB.102.041106), [arXiv:2004.03001](https://arxiv.org/abs/2004.03001) — Breite 4 als Sonderfall
- Y.-F. Jiang, T. P. Devereaux, H.-C. Jiang, *Ground state phase diagram and superconductivity of the doped Hubbard model on six-leg square cylinders*, [Phys. Rev. B 109, 085121 (2024)](https://doi.org/10.1103/PhysRevB.109.085121), [arXiv:2303.15541](https://arxiv.org/abs/2303.15541) — Zylinder der Breite 6
- H.-C. Jiang, T. P. Devereaux, S. A. Kivelson, *Competition between charge-density-wave and superconducting orders on eight-leg square Hubbard cylinders*, [npj Quantum Mater. 11, 80 (2026)](https://doi.org/10.1038/s41535-026-00910-7), [arXiv:2511.18644](https://arxiv.org/abs/2511.18644) — Zylinder der Breite 8
- T. A. Maier, M. Jarrell, T. C. Schulthess et al., *Systematic study of d-wave superconductivity in the 2D repulsive Hubbard model*, [Phys. Rev. Lett. 95, 237001 (2005)](https://doi.org/10.1103/PhysRevLett.95.237001), [arXiv:cond-mat/0504529](https://arxiv.org/abs/cond-mat/0504529) — DCA: Cluster-Größenabhängigkeit
- S. Zhang, J. Carlson, J. E. Gubernatis, *Pairing Correlations in the Two-Dimensional Hubbard Model*, [Phys. Rev. Lett. 78, 4486 (1997)](https://doi.org/10.1103/PhysRevLett.78.4486), [arXiv:cond-mat/9703017](https://arxiv.org/abs/cond-mat/9703017) — Paarkorrelation unter freiem Gas
- S. R. White, *Density matrix formulation for quantum renormalization groups*, [Phys. Rev. Lett. 69, 2863 (1992)](https://doi.org/10.1103/physrevlett.69.2863) — DMRG
- E. Gull, A. J. Millis, *Energetics of superconductivity in the two-dimensional Hubbard model*, [Phys. Rev. B 86, 241106 (2012)](https://doi.org/10.1103/physrevb.86.241106) — Größe der Kondensationsenergie

## Weitere in den Notizen zitierte Arbeiten

- F. F. Assaad, W. Hanke, D. J. Scalapino, *Temperature Derivative of the Superfluid Density in the Attractive Hubbard model*, [Phys. Rev. B 49, 4327 (1994)](https://doi.org/10.1103/PhysRevB.49.4327), [arXiv:cond-mat/9310025](https://arxiv.org/abs/cond-mat/9310025)
- E. Berg, M. A. Metlitski, S. Sachdev, *Sign-problem-free quantum Monte Carlo of the onset of antiferromagnetism in metals*, [Science 338, 1606 (2012)](https://doi.org/10.1126/science.1227769), [arXiv:1206.0742](https://arxiv.org/abs/1206.0742)
- Z. Cao, J. Li, J. Su et al., *p-wave superconductivity induced by nearest-neighbor attraction in the square-lattice extended Hubbard model*, [arXiv:2408.01113](https://arxiv.org/abs/2408.01113) (2024)
- X. Chen, J. P. F. LeBlanc, E. Gull, *Superconducting Fluctuations in the Normal State of the Two-Dimensional Hubbard Model*, [Phys. Rev. Lett. 115, 116402 (2015)](https://doi.org/10.1103/PhysRevLett.115.116402), [arXiv:1507.04475](https://arxiv.org/abs/1507.04475)
- F. Chen, F. D. M. Haldane, D. N. Sheng, *Global Phase Diagram of D-wave Superconductivity in the Square-Lattice t-J Model*, [PNAS 122, e2420963122 (2025)](https://doi.org/10.1073/pnas.2420963122), [arXiv:2311.15092](https://arxiv.org/abs/2311.15092)
- Z.-H. Cui, J. Yang, J. Tölle et al., *Ab initio quantum many-body description of superconducting trends in the cuprates*, [Nat. Commun. 16, 1845 (2025)](https://doi.org/10.1038/s41467-025-56883-x), [arXiv:2306.16561](https://arxiv.org/abs/2306.16561)
- E. Dagotto, *Correlated Electrons in High Temperature Superconductors*, [Rev. Mod. Phys. 66, 763 (1994)](https://doi.org/10.1103/RevModPhys.66.763), [arXiv:cond-mat/9311013](https://arxiv.org/abs/cond-mat/9311013)
- M. Dolfi, B. Bauer, S. Keller, M. Troyer, *Pair Correlations in Doped Hubbard Ladders*, [Phys. Rev. B 92, 195139 (2015)](https://doi.org/10.1103/PhysRevB.92.195139), [arXiv:1509.04709](https://arxiv.org/abs/1509.04709)
- R. A. Fontenele, N. C. Costa, T. Paiva, R. R. dos Santos, *Effects of next-nearest neighbor hopping on the pairing and critical temperatures of the attractive Hubbard model on a square lattice*, [Phys. Rev. B 113, 104519 (2026)](https://doi.org/10.1103/tgs1-r698), [arXiv:2503.06753](https://arxiv.org/abs/2503.06753)
- M. H. Gerlach, Y. Schattner, E. Berg, S. Trebst, *Quantum critical properties of a metallic spin density wave transition*, [Phys. Rev. B 95, 035124 (2017)](https://doi.org/10.1103/PhysRevB.95.035124), [arXiv:1609.08620](https://arxiv.org/abs/1609.08620)
- S. Gong, W. Zhu, D. N. Sheng, *Robust d-wave superconductivity in the square-lattice t-J model*, [Phys. Rev. Lett. 127, 097003 (2021)](https://doi.org/10.1103/PhysRevLett.127.097003), [arXiv:2104.03758](https://arxiv.org/abs/2104.03758)
- J. Hofer, T. Schneider, J. M. Singer et al., *Torque magnetometry on single-crystal high temperature superconductors near the critical temperature: a scaling approach*, [Phys. Rev. B 62, 631 (2000)](https://doi.org/10.1103/PhysRevB.62.631), [arXiv:cond-mat/9912052](https://arxiv.org/abs/cond-mat/9912052)
- M. Izquierdo, D. C. Freitas, D. Colson et al., *Charge order and suppression of superconductivity in HgBa2CuO4 at high pressures*, [arXiv:1510.03750](https://arxiv.org/abs/1510.03750) (2015)
- S. Jiang, D. J. Scalapino, S. R. White, *Ground State Phase Diagram of the t-t′-J model*, [PNAS 118, e2109978118 (2021)](https://doi.org/10.1073/pnas.2109978118), [arXiv:2104.10149](https://arxiv.org/abs/2104.10149)
- S. Jiang, D. J. Scalapino, S. R. White, *Pairing Properties of the t-t′-t′′-J model*, [Phys. Rev. B 106, 174507 (2022)](https://doi.org/10.1103/PhysRevB.106.174507), [arXiv:2206.07812](https://arxiv.org/abs/2206.07812)
- R. Kaneko, M. Imada, *Microscopic mechanism of high-temperature superconductivity revealed by ab initio studies on hole-doped multilayer cuprates HgBa2Ca2Cu3O8 under pressure*, [Phys. Rev. Research 8, 043024 (2026)](https://doi.org/10.1103/qqvw-ltth), [arXiv:2606.08181](https://arxiv.org/abs/2606.08181)
- S. Karakuzu, K. Seki, S. Sorella, *Study of the superconducting order parameter in the negative-U 2D-Hubbard model by grand-canonical twist-averaged boundary conditions*, [Phys. Rev. B 98, 075156 (2018)](https://doi.org/10.1103/PhysRevB.98.075156), [arXiv:1806.06736](https://arxiv.org/abs/1806.06736)
- H. Karlsson, J. S. Hofmann, A. Wietek, *Cooper Condensation and Pair Wave Functions in Strongly Correlated Electrons*, [Phys. Rev. B 114, 055133 (2026)](https://doi.org/10.1103/q1dy-gsmh), [arXiv:2601.18868](https://arxiv.org/abs/2601.18868)
- M. Kitatani, T. Schäfer, H. Aoki, K. Held, *Why the critical temperature of high-T c cuprate superconductors is so low: The importance of the dynamical vertex structure*, [Phys. Rev. B 99, 041115 (2019)](https://doi.org/10.1103/PhysRevB.99.041115), [arXiv:1801.05991](https://arxiv.org/abs/1801.05991)
- X. Lu, F. Chen, W. Zhu et al., *Emergent Superconductivity and Competing Charge Orders in Hole-Doped Square-Lattice t-J Model*, [Phys. Rev. Lett. 132, 066002 (2024)](https://doi.org/10.1103/PhysRevLett.132.066002), [arXiv:2304.03963](https://arxiv.org/abs/2304.03963)
- T. A. Maier, D. J. Scalapino, *Pair Structure and the Pairing Interaction in a Bilayer Hubbard Model*, [arXiv:1107.0401](https://arxiv.org/abs/1107.0401) (2011)
- J.-B. Morée, Y. Yamaji, M. Imada, *Dome structure in pressure dependence of superconducting transition temperature for HgBa2Ca2Cu3O8 -- Studies by ab initio low-energy effective Hamiltonian*, [Phys. Rev. Research 6, 023163 (2024)](https://doi.org/10.1103/PhysRevResearch.6.023163), [arXiv:2312.16402](https://arxiv.org/abs/2312.16402)
- T. Paiva, R. Scalettar, M. Randeria, N. Trivedi, *Fermions in 2D Optical Lattices: Temperature and Entropy Scales for Observing Antiferromagnetism and Superfluidity*, [Phys. Rev. Lett. 104, 066406 (2010)](https://doi.org/10.1103/PhysRevLett.104.066406), [arXiv:0906.2141](https://arxiv.org/abs/0906.2141)
- C. Peng, Y. Wang, J. Wen et al., *Enhanced superconductivity by near-neighbor attraction in the doped Hubbard model*, [Phys. Rev. B 107, L201102 (2023)](https://doi.org/10.1103/PhysRevB.107.L201102), [arXiv:2206.03486](https://arxiv.org/abs/2206.03486)
- B. Ponsioen, S. S. Chung, P. Corboz, *Superconducting stripes in the hole-doped three-band Hubbard model*, [Phys. Rev. B 108, 205154 (2023)](https://doi.org/10.1103/PhysRevB.108.205154), [arXiv:2306.12910](https://arxiv.org/abs/2306.12910)
- G. Romare, D. Shaffer, A. Levchenko et al., *Superconductivity near two-dimensional Van Hove singularities: a determinant quantum Monte Carlo study*, [Phys. Rev. B 114, 204506 (2026)](https://doi.org/10.1103/s8kf-crkv), [arXiv:2604.13161](https://arxiv.org/abs/2604.13161)
- D. J. Scalapino, *Numerical Studies of the 2D Hubbard Model*, [arXiv:cond-mat/0610710](https://arxiv.org/abs/cond-mat/0610710) (2006)
- Y. Schattner, M. H. Gerlach, S. Trebst, E. Berg, *Competing Orders in a Nearly Antiferromagnetic Metal*, [Phys. Rev. Lett. 117, 097002 (2016)](https://doi.org/10.1103/PhysRevLett.117.097002), [arXiv:1512.07257](https://arxiv.org/abs/1512.07257)
- Y. Shen, G.-M. Zhang, M. Qin, *Reexamining doped two-legged Hubbard ladders*, [Phys. Rev. B 108, 165113 (2023)](https://doi.org/10.1103/PhysRevB.108.165113), [arXiv:2303.16487](https://arxiv.org/abs/2303.16487)
- H. Shi, S. Chiesa, S. Zhang, *Exact Numerical Results on the Ground State of Strongly Interacting Fermi Gases in Two Dimensions*, [Phys. Rev. A 92, 033603 (2015)](https://doi.org/10.1103/PhysRevA.92.033603), [arXiv:1504.00925](https://arxiv.org/abs/1504.00925)
- P. Staar, T. Maier, T. Schulthess, *Two-particle correlations in a dynamic cluster approximation with continuous momentum dependence: Superconductivity in the 2D Hubbard model*, [Phys. Rev. B 89, 195133 (2014)](https://doi.org/10.1103/PhysRevB.89.195133), [arXiv:1402.4329](https://arxiv.org/abs/1402.4329)
- S. Wang, J. Zhang, J. Yan et al., *The Strain Derivatives of Tc in HgBa2CuO4+δ: CuO2 Plane Alone is Not Enough*, [Phys. Rev. B 89, 024515 (2014)](https://doi.org/10.1103/PhysRevB.89.024515), [arXiv:1310.0148](https://arxiv.org/abs/1310.0148)
- W. O. Wang, T. P. Devereaux, *Finite-temperature signatures of underlying superconductivity in the electron-doped Hubbard model*, [arXiv:2510.16616](https://arxiv.org/abs/2510.16616) (2025)
- X. Wang, H. Q. Lin, *Sign-Free Evidence for a d-Wave Superfluid Stiffness Dome in the Doped Hubbard Model*, [arXiv:2604.01737](https://arxiv.org/abs/2604.01737) (2026)
- M. Yao, D. Wang, Q.-H. Wang, *Determinant quantum Monte Carlo for the half-filled Hubbard model with nonlocal density-density interactions*, [Phys. Rev. B 106, 195121 (2022)](https://doi.org/10.1103/PhysRevB.106.195121), [arXiv:2207.11555](https://arxiv.org/abs/2207.11555)

---

**Beim Weiterverwenden:** Wer mit unserem Code Ergebnisse veröffentlicht, sollte die benutzte Software aus dem ersten Abschnitt zitieren. Mehrere dieser Projekte bitten ausdrücklich darum.
