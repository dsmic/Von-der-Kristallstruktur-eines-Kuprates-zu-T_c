# Code-Übersicht und Konventionen

Stand 9.12.2026, VAFQMC ergänzt 21.12.2026. Alle Programme liegen in `code/`, Python im conda-Env `NetKet`, Julia-Projekte in `code/jl` (DQMC) bzw. global (ITensors).
Namen der Läufe und Datenorte: `laeufe_namen.md`.

## NQS (Grundzustand, GPU)

| Datei | Zweck |
|---|---|
| `nqs_sbp.py` | **Hauptprogramm.** SBP-Transformer (Paarteil + Backflow, nach arXiv:2608.12465), MinSR (`--momentum`: SPRING-artig, nie benutzt). Twist `A`/`--dir`, Ränder `--phx/--phy`, $t'$,$t''$ (`--tp/--tpp`), komplexer Backflow `--cy`, d-Wellen-Saat `--dw`, abklingende lr `--decay`, Checkpoint `--resume`, `--spinproj` (Spinflip-Projektion), `--symdump`, Messungen `--current` (Strom), `--pair` ($P_d$), `--eloc` (Dichte, $N(q)$, $S(q)$) |
| `nqs_sbp_qp.py` | wie `nqs_sbp.py`, zusätzlich Quasiteilchen ($N_\uparrow=N_\downarrow+1$, `--qK`), `--qp64` (Determinante in complex128), `--rollback` (NaN-Schutz) |
| `nqs_sym_ana.py` | Symmetrie-Eigenwerte (C4, Mx, Md, Spinflip) und ED-Überlapp eines NQS-Zustands aus `nqs_sbp.py --symdump` |
| `shell_agp_44.py` | 4×4 7+7: Schalenmodell (2↑2↓ in 6-facher Schale, 1. Ordnung U), Symmetriezerlegung, beste Fidelity eines reinen Paarprodukts (AGP) je Symmetriesektor |
| `shell_check.py` | Freie Schalenstruktur (Dispersion wie nqs_sbp.py): geschlossen/offen, Lücke zum nächsten Niveau, für 16×8 APBC-y und 12×6 |
| `struct_fac.py` | Spin- und Dichtestrukturfaktor S(q), N(q) aus symdump-npz (Platz i = x + Lx·y): größte Maxima, Zeilen/Spalten |
| `trunc_mpack.py` | Lokalitätstest (Stufe a): attn und W jenseits Abstand R auf null setzen, Auswertung mit nqs_sbp.py --iters 0 |
| `qp_fit126.py`, `qp_fit126_plot.py` | BCS-Fit der 12×6-QP-Energien (C4 und nematisch, χ²-Profil in Δ0); Abbildungen notes/abb/qp_fit126.pdf |
| `transfer_loc.py` | lokalen SBP-Zustand (Fensterformat) auf anderes Gitter/Twist übertragen: f0 nächstes Bild + Eichphase e^{i a0.r}, W-Fenster mit Phase; --bgscale (attn_bg × nfar_alt/nfar_neu), --nophase, --seed |
| `transfer_full.py` | volles SBP (nqs_sbp.py) auf anderes Gitter/Rand: attn, W, f0 per nächstem Bild mit Eichphasen, Größenunabhängiges bleibt; `--seedf0` |
| `nqs_sbp_loc.py` | SBP mit größenunabhängigen Parametern: `--local R` (attn/W nur im Fenster \|i−j\| ≤ R), `--attnbg`/`--wbg` (konstanter Untergrund außerhalb), `--f0from`, `--f0only` (nur f0 trainiert, Rest eingefroren als model_state; mpack im Standardformat); rechnet volle Zustände um, überträgt Fenstergewichte zwischen Gittern |
| `nqs_sbp_joint.py` | EIN SBP-Zustand gemeinsam auf mehreren Clustern (`--cl Lx,Ly,Nup,Ndn,px,py`, px/py in π): attn/W/f0 auf einem Fenster physikalischer Verschiebungen, pro Cluster als Summe über die Bilder (mit Eichphase e^{i a0·r}, Hülle e^{−λ\|r\|} pro Bild); gestapeltes minSR, Gewichte Ns_max/Ns_i; Ausgabe Fenster-mpack + mpack pro Cluster im nqs_sbp.py-Format; `--init x --initgeo` (aus nqs_sbp.py), `--initjoint`, `--export`. Geprüft 12.12.: 1 Cluster identisch mit nqs_sbp.py (Energie, Export, Trainingsverlauf bei ungeradem L) |
| `linresp.py`, `phase_resp.py`, `phase_fit.py` | Tangentialmethode und Phasen-Antwort (aufgerufen aus `nqs_sbp.py`; verworfen) |
| `nk_patch.py` | Laufzeit-Workaround NetKet 3.20.3 + JAX 0.8.0 (Chunking in shard_map) |
| `nqs_ahm.py`, `nqs_sbp_v1.py` | ältere Ansätze (AGP + Jastrow + MLP; erste SBP-Version), nur noch historisch |
| `pd_wick.py`, `free_ref.py`, `freegas_shell.py` | Referenzen freier Fermionen: $P_d$ (Wick), Energien, Schalenlücken |

**Versionen von `nqs_sbp.py`** (auf der Box liegen mehrere nebeneinander, md5 der ersten 8 Zeichen):

| Box-Datei | md5 | Stand | Neu gegenüber Vorgänger |
|---|---|---|---|
| `nqs_sbp.py` | b051f496 | 5.12. | `--decay` |
| `nqs_sbp2.py` | 062e2cb3 | 6.12. | Checkpoint/`--resume` (vermutlich; laut Logbuch 6.12.) |
| `nqs_sbp3.py` | c5962430 | 7.12. | 2D $N(q)$/$S(q)$, Fix für `--eloc` + `--pair` |
| `nqs_sbp4.py` | d4c782f9 | 8.12. | `--current`; **= lokales `code/nqs_sbp.py`** |
| `nqs_sbp_qp.py` | 60c14d6b | 9.12. | Quasiteilchen; `--rollback`, `--qp64` auch für gerades N |
| `nqs_sbp_qp.py` (neu) | 520bc24c | 11.12. | Fix: QP-Impuls bei antiperiodischem Rand (K ohne +a0), getestet 6×6 APBC U=0 exakt |

Ab 9.12. sind Codeversionen in git (lokales Repository) festgehalten; neue Varianten nicht mehr als Kopie anlegen, sondern committen und auf die Box kopieren.
Die Box-Dateien `nqs_sbp_v2.py` … `_v12.py` sind Zwischenstände vom 26.11.–1.12. Welche Version einen Lauf erzeugt hat, steht in
`laeufe_index.md` (Spalte Skript).

## VAFQMC (GPU, ab 12.12.)

Arbeitskopie in `vafqmc/`, versioniert in `code/`. Anwendung: `tutorial_vafqmc.md` (Anhang: Skripte); Optionen: `python vafqmc_par.py --help`
und die Modulköpfe; Läufe: `laeufe_vafqmc.md`. Produktionsstand bis 21.12.: Git-Tag `vafqmc-produktion-2026-12` (Archiv-Historie, s. `betrieb.md`).

| Datei | Zweck |
|---|---|
| `vafqmc_par.py` | **Hauptprogramm** (Training mit SR, Auswertung): kanonisch `--mf n` (+ `--stripe P`), BCS `--nambu` mit Zahlprojektion `--nproj/--n0`, `--psample`, `--mu_center`, Twist `--tsx/--tsy/--wind`; Messungen `--pair`, `--rho_a`, `--rho_q`, `--corr`, `--h2` |
| `vafqmc_mf.py` | Sorella-Ansatz kanonisch (Slater-Zustand, Propagator-Parameter alpha, Streifenprofile, adiabatische Orbitalwahl im Twist) |
| `vafqmc_nambu.py` | BCS-Ansatz (Nambu): Builder mit Twist/Windung/Streifen, Schätzer, projizierter Sweep mit verzögerten Updates |
| `vafqmc_fast.py` | fusionierter Gradient (Standardpfad), projizierte E_L |
| `vafqmc_rho.py` | Steifigkeit d⟨J⟩/dA bei festen Parametern, auch getwistete Basis und transversale Moden |
| `fac_ana.py`, `fac2_ana.py`, `proj8_ana.py`, `field_response*.py`, `tail_error.py`, `feldfaktor_genauigkeit.py` | Steifigkeit mit Faktor auf dem Feld (`--rho_fac`, `--rho_fac2`, `--allflip`): Auswertung, viele Parameter, Fehlerbalken bei Ausreißern; `tutorial_feldfaktor.md` |
| `vafqmc_ising.py`, `vafqmc.py` | Ising-HS-Sweep; gemeinsame Bausteine (Hüpfmatrix, P_d-Spezifikation, Statistik) |
| `can2nambu.py`, `mu_twists.py` | kanonischen Zustand in den Nambu-Ansatz umrechnen (`TWIST`, `STRIPE_DIR`); μ0 je Twist |
| `init_layers.py`, `extrap_params.py` | Startparameter für andere Schichtzahl bzw. Projektionszeit |
| `test_*.py` | exakte Tests (U = 0, Fock-Raum, Aufzählung, finite Differenzen); vor Änderungen am Kern laufen lassen |
| `diag_sectors.py`, `time_sweep.py` | Teilchenzahl-Sektoren eines BCS-Zustands; Zeitmessung der Sweeps |
| `fig_*.py` | Abbildungen der Tutorials; laufen ohne Rohdaten (Zahlen aus `ref/`) |
| `ref/`, `make_ref.py` | kleine öffentliche Datendateien (gezeichnete Zahlen, trainierte Zustände) und das Skript, das sie aus den Rohdaten sammelt |
| `tut_klein.py`, `tut_steifigkeit.py`, `tut_dqmc_compare.py` | Beispiele der Tutorials |

## Cluster-DMFT (ab 25.12.)

Anwendung: `tutorial_cluster_dmft.md`. Ergebnisse in `data/cdmft`.

| Datei | Zweck |
|---|---|
| `cdmft.py` | 2×2 Cellular DMFT bei T = 0 mit d-Welle: Schleife, Fit des Bades, Gitter, Steifigkeit; Löser in Plätzen (16 Badzustände) |
| `cdmft_k.py` | Löser in Clusterimpulsen, viermal kleinere Sektoren (8, 16, 24 Badzustände) |
| `cdmft_gpu.py` | derselbe Löser mit JAX für Karten ab 8 GB, mit Zwischenständen (`.ckpt`) |
| `cdmft_dca.py` | DCA statt Cellular DMFT (Band in Impulsbereichen, Steifigkeit mit den Sprüngen an den Bereichsgrenzen); `SOLVER=gpu` |
| `cdmft_rho.py` | Steifigkeit gespeicherter Lösungen: verfeinertes Impulsgitter für A → 0, `finite_field` für endliches A |
| `test_cdmft.py`, `cdmft_k.py test`, `cdmft_gpu.py test` | exakte Tests |
| `tut_cdmft.py`, `fig_cdmft.py`, `cdmft_ref.py` | Beispiel, Abbildungen und deren Zahlen (`ref/cdmft.json`) |

## ED (exakt, i9)

| Datei | Zweck |
|---|---|
| `ed_lanczos.py` | Grundzustand + erster Zustand, einfaches Lanczos, beliebiges $N_\uparrow,N_\downarrow$, Twist $A$ (nur nn-Hüpfen, $t'=0$). Ergebnis an `data/ed/ed_lanczos.jsonl` |
| `ed_lanczos_tt.py` | wie ed_lanczos.py, aber mit $t'$, $t''$ und Twists phx, phy, Hamiltonian wie nqs_sbp.py. Ergebnis an `data/ed/ed_lanczos_tt.jsonl` |
| `ed_lanczos_nb.py` | numba-parallele matrixfreie ED (reell float64, Twists 0/π als Randvorzeichen bx, by), 3-Vektor-Lanczos, ~25 B/Zustand; 6×3 8+8 (1,9e9 Zustände) auf dem i9. Aufruf `Lx Ly Nup Ndn U tp tpp bx by`, Ergebnis an `data/ed/ed_lanczos_tt.jsonl` ("code": "nb") |
| `ed_lanczos_k.py`, `flux_k_u0.py` | dasselbe im Impulssektor $T_x$ (Byers–Yang), U=0-Referenz |
| `ed_ksector.py` | Sektoren $K\in\{0,\pi\}^2$ |
| `ed_ksym.py` | wie `ed_ksector.py`, mit Eigenvektor (`--save`) und Symmetrie-Eigenwerten; `--irrep A1|A2|B1|B2` projiziert auf einen C4v-Sektor (nur Lx = Ly); Ergebnis `data/ed/ed_ksym.jsonl` |
| `ed_flux.py`, `ed_ahm.py` | attraktives Modell mit Twist; großkanonisch bei endlichem $T$ |
| `ed_current_bound.py` | Steifigkeit aus Stromfluktuationen des exakten Grundzustands: Schranken $\rho_n$, Anregungsspektrum des Stroms (`tutorial_steifigkeit.md`, Abschnitt 11) |

## DQMC (attraktiv, i9)

`code/jl` (SmoQyDQMC-Projekt), Startskripte `stage*_runs.sh`/`stage*_queue.sh`, Auswertung `smoqy_read.py` (Konventionen, Stabilität)
und `stage*_ana.py`, `compare_stage1.py`. Anwendung und kleines Beispiel (`tut_dqmc_runs.sh`): `tutorial_dqmc.md`.

## DMRG (Zylinder, i9)

| Datei | Zweck |
|---|---|
| `dmrg_cyl.jl` | ITensors-DMRG, $t$-$t'$-$t''$-Hubbard auf Zylinder (gewählt; `dmrg_cyl.py` = TeNPy-Variante, langsamer) |
| `dmrg_b2.py`, `b2_pair.py` | block2 mit SU(2), Paarkorrelationen |
| `dmrg_jos.jl`, `jos_bonds.jl` | Josephson-Steifigkeit mit Randpaarfeldern |
| `dmrg_analyze.py`, `dmrg_G.jl`, `plot_stripes.py` | $\chi$-Extrapolation, $K_{SC}$/$K_{CDW}$, $G(r)$, Streifenbild |

## Effektives d-Wellen-Modell (i9)

| Datei | Zweck |
|---|---|
| `dwave_phase_mc.py` | BdG im k-Raum ($\rho(T)$, $\mu(n)$) + Phasen-MC auf jedem Platz (verworfen, k-Raum-Teil wird weiterverwendet) |
| `kt_rg_qp.py` | KT-Renormierung mit $\rho_b(T)$ aus thermischen Quasiteilchen; `--Db` = $\Delta_0/4$ in $t_{\rm eff}$. **Aus `code/` starten** (liest `dwave_phase_mc.py` relativ) |
| `dwave_block_mc.py` | Blockphasen-MC mit exakten BdG-Fermionen, Helizitätsmodul |
| `dwave_c.py` | einfache Quasiteilchen-Abschätzung von $c_d$ |

## Sonstiges

`make_run_index.py` (Lauf-Index), `plot_*.py` (Abbildungen in `plots/`), `sign_fock.py`, `tj_fock.py`, `lieb_W.py` (Vorzeichenprojekt).

## Versionierte Nebenverzeichnisse

| Ort | Inhalt |
|---|---|
| `code/runs/<dir>/` | Kopien der Start- und Warteschlangen-Skripte der Läufe in `data/nqs/<dir>/` (VAFQMC ab 17.12., einige ältere Box/i9-Skripte) |
| `code/vast/` | vast-Werkzeuge: `vast_setup.sh`, `env.sh`, `idle20.sh` (Instanz), `watch_v.sh` (i9, Abholen) |
| `code/environment.yml`, `code/environment_dft.yml` | Python-Umgebung `NetKet` (Versionen 21.12.), DFT-Umgebung `dft` (QE, Wannier90) |
| `hg1201/` | DFT/Wannier/cRPA-Eingaben, Skripte und `hr_params.jsonl` (Ausgaben bleiben unversioniert); Übersicht `hg1201/README.md` |

## Konventionen

- **Gitter:** Länge × Breite, in den Programmen `Lx Ly`. Plätze im NQS $i = x + L_x\,y$; block2 (`b2_pair.py`) dagegen $i = x\,L_y + y$; sonst siehe Docstring.
- **Modell:** $H=-\sum t_{ij}e^{i\phi_{ij}}c^\dagger_ic_j+U\sum n_\uparrow n_\downarrow$, $t=1$; Hg: $t'=-0{,}19$, $t''=+0{,}18$.
- **Twist:** $A$ = Peierls-Phase pro Bindung in Richtung `--dir` (Elektronenphase), Paarphase $2A$. Ein $t''$-Sprung bekommt $2A$.
- **Steifigkeit:** $E(A)-E(0)=2N\rho A^2$; Strom $\rho=\langle\partial H/\partial A\rangle/(4NA)$; KT-Kriterium $\rho(T_{KT})=2T_{KT}/\pi$.
  DQMC: $\rho_s=(\langle-k_x\rangle-\Lambda_T)/4$ pro Platz (`smoqy_read.py`), dieselbe Normierung.
- **Diamagnetische Schranke:** $-\sum_b D_b^2\langle h_b\rangle/(4N)$ über alle Bindungen; `kin_x` in den JSONs ist nur der nn-Anteil.
- **Ränder:** `--phx π` = APBC in x. Der Paarimpuls $Q=2\,$`phx`$/L_x$ wird automatisch gesetzt.
- **Quasiteilchen:** `--qK kx,ky` gibt $K=(2\pi k_x/L_x, 2\pi k_y/L_y)$ + Twist-Offset; Elektron entfernen = $(N/2, N/2-1)$ bei $K=-q$.
- **Effektives Modell:** $t_{\rm eff}=f\,t$, $\Delta_k=2D_b(\cos k_x-\cos k_y)$, $\Delta_0=4D_b$, $c=T_{KT}/\rho(0)$.
- **Experiment:** $J=\hbar^2d/(4\mu_0e^2\lambda_{ab}^2)$ mit $d=0{,}951$ nm ist dasselbe $\rho$ (in Energieeinheiten).
| `qp_fit1212.py` | BCS-Fit der 12×12-QP-Energien (q1212_*), χ²-Profil in Δ0 |
| `qp_fit1212b.py` | QP-Analyse beider 12×12-Serien gegen A0c: Paare 2E + Mittelpunkt, BCS-Fit mit/ohne Asymmetrie |
