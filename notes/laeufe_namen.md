# Namensschema der Läufe und Übersicht der übrigen Daten

Stand 9.12.2026. Die vollständige Tabelle aller NQS-Läufe mit Parametern und Ergebnissen ist `laeufe_index.md`.
Sie wird mit `python code/make_run_index.py <Kopie von Box:~/tmp/ahm_nqs>` neu erzeugt. Dieses Blatt erklärt die Kürzel.

## NQS: Aufbau eines Namens

`<Präfix><Gitter>[n<N↑>]_<Zustand>[_<Variante>]`, zum Beispiel `th126_x0.10_cy2`, `p44n5_A0c_cy`, `fh168_y0.05`.

**Präfix (Modell bzw. Zweck):**

| Präfix | Bedeutung |
|---|---|
| `s` | erste SBP-Serie, attraktiv $U=-4$ (4×4, 8×4, 8×8) |
| `r44`, `b44`, `c44`, `n44` | attraktiv 4×4: `r` 4+4; `b`/`c`/`n` 7+7 mit Varianten (`c` = `--cy`, `n` = lr 0,005) |
| `p` | repulsiv $U=8$, $t'=0$ (4×4: `p44n5`, `p44n7`, `p44n8`; 4×16: `p416`) |
| `q` | repulsiv, $t'=0$ (4×8: `q48a` APBC-y, `q48p` PBC; 4×16 `q416a`; 12×6 `q126`) |
| `h` | repulsiv, Hg-Parameter ($t'=-0{,}19$, $t''=0{,}18$) |
| `x126` | Xu-Punkt $t'=-0{,}2$ ohne $t''$ |
| `tq126`, `th126` | Twist-Serie 12×6 ($t'=0$ bzw. Hg), vorwärts vom Grundzustand `q126_s1`/`h126_s1` |
| `fq126` | 12×6 $t'=0$ vorwärts mit abklingender Lernrate |
| `rq126`, `rh168` | rückwärts: kalt im Twist gestartet, dann bei A=0 und A nachtrainiert |
| `fh168` | 16×8 Hg, A-Scan vorwärts mit Strommessung (Endergebnis $\rho_x$, $\rho_y$) |
| `cj168`, `cr168` | reine Messläufe an 16×8-Zuständen: Strom (`cj`), Korrelationen (`cr`) |
| `pd…`, `sq…` | reine Messläufe: Paarkorrelation $P_d(r)$ an vorhandenen Zuständen |
| `by44u8`, `by44m4` | Byers–Yang 4×4 5+5 bei $\theta=\pm\pi$, $U=8$ bzw. $-4$, mit/ohne Paarimpuls (`Q`/`noQ`) |
| `qp0` | Quasiteilchen-Ansatz bei $U=0$ auf 12×6 (Hg) |
| `qp44`, `qa44` | Quasiteilchen 4×4 7+6 bzw. 7+7, $U=8$ (`qa` mit Twist A=0,3); ungeeignet (entartet) |
| `q5_54`, `q5_65` | Quasiteilchen 4×4 5+4 und 6+5 aus `p44n5_A0c_cy` (Test gegen ED bestanden, 9.12.) |
| `s77_…` | 4×4 7+7 Symmetrie-Diagnose (9.12.; nicht mit der alten `s`-Serie verwechseln): `_ft` Spinprojektion ab `p44n7_A0`, `_dw` d-Wellen-Saat, `_dwp` d-Saat + Spinprojektion, `_dwpc` Fortsetzung von `_dwp` (i9-CPU, `data/nqs/i9/runs77c.sh`) |
| `s66_…` | 4×4 6+6 U=8 Test der Schalenerklärung (9.12., **i9-CPU**, `data/nqs/i9/runs66.sh`): `_A0` Fermi-Saat, Einstellungen wie `s77_dw` |
| `tx126_…` | 12×6 Hg **APBC-x 30+30** (n 0.833), Test Randbedingungs-/Schalen-Bias von ρ (10.12., Box `runtest1.sh`): `_A0` Warmstart von th126_A0c_cy2, `_x0.05` Strom bei A=0.05; Partner `th126_x0.05` (PBC 31+31, gleiches Protokoll ns 2048 + `--current`) |
| `…sd` | nur `--symdump` (Samples + ψ(gx)), keine Optimierung: `th126sd` (12×6), `fh168sd` (16×8, i9 `runi9b.sh`) |
| `q126h_rem…`, `q126h_add…` | Quasiteilchen 12×6 Hg: Elektron entfernen (31+30) bzw. hinzufügen (32+31), Ziffern = Impulsindex des Lochs bzw. Teilchens |
| `loc126_…` | Lokalitätstest 12×6 (data/nqs/loc, 3070: v3070/): `_ctrl` Kontrolle th126_A0c_cy2, `_R3b` lokal R=3 (--local R --attnbg --wbg) 120 it, `_R3c` +200 it, `_R4c` 320 it, `_R3x0.05` R3c mit A=0.05 + Strom (ρ lokal); `_R*e` (hart abgeschnitten) abgebrochen |
| `loc168_c0/c1` | Stufe c 16×8, nur Auswertung: c0 = fh168_A0 auf R=3-Fenster, c1 = Fenstergewichte von loc126_R3c + f0 von fh168_A0; `c1r` = c1 nachtrainiert (100 it); `c2`/`c2n` = R3c per transfer_loc.py (eigenes f0 nächstes Bild, mit/ohne Eichphase), `c3` = c2 mit attn_bg × 44/99 (--bgscale), `c1re` = Auswertung von c1r.mpack, `c1r2` = c1r +150 it lr 0.02 (instabil), `c1r3` = dito lr 0.005 (Box); `f0c3` = c3_init mit nur f0 nachtrainiert (--f0only, 80 it, Box): Übertragbarkeit des Korrelationsteils; `*_init.mpack` = Startdateien |
| `t44*` | 4×4-Tests des lokalen Ansatzes (i9, data/nqs/loc) |
| `seed77`, `seeddw77`, `*_sym.npz` | Symmetrie-Messungen (`--symdump`) in `data/nqs/sym/` |
| `test`, `t1`, `t2`, `stest`, `ctest`, `qpdbg*`, `val126`, `h168_test*` | Funktions- und Zeittests |

**Zustand:**

| Teil | Bedeutung |
|---|---|
| `_A0` | Grundzustand bei A=0 (meist kalt) |
| `_A0c` | Kontrollfortsetzung bei A=0 mit derselben Geschichte wie der Twist-Partner (fairer Vergleich für $\Delta E$) |
| `_x0.10`, `_y0.05`, `_A0.1` | Twist $A$ entlang x bzw. y (bei `_A…` entlang x) |
| `_s1`, `_s2` | Grundzustand, erste/zweite Serie |
| `_K11` | Quasiteilchen-Impuls $K=(2\pi/L_x\cdot1,\,2\pi/L_y\cdot1)$ (`--qK 1,1`) |

**Varianten:** `_cy` komplexer Backflow; `_cy2` Fortsetzung mit abklingender Lernrate; `_s`/`_b` kleines bzw. großes Netz; `_h2`
Sampler mit Diagonalsprüngen.

## Wo was liegt

| Was | Ort |
|---|---|
| NQS-Läufe (alle) | Box `~/tmp/ahm_nqs` (json, out, mpack, Startskripte `run*.sh`); Sicherung auf dem i9 in `data/nqs/box/` (Stand der letzten rsync) |
| NQS-Endergebnisse lokal | `data/nqs/` (4×8, 4×4), `data/nqs/hist/` (12×6), `data/nqs/rh168/` (16×8, darin `ascan/final/`) |
| Tangentialmethode | `data/nqs/phaseresp/` |
| ED (4×4, alle Sektoren, Twists) | `data/ed/ed_lanczos.jsonl` (eine JSON-Zeile pro Lauf), Fluss nach Sektoren `data/ed/ed_flux_k.jsonl` |
| DQMC attraktiv (SmoQyDQMC) | `data/stage0`–`stage1` (Tests), `stage2*` ($n=1/2$), `stage3*` ($n=7/8$), `bench` (Laufzeit); Name `ahm_U…_n…_L…_b…_dt…` |
| DMRG Zylinder | `data/dmrg/`: `v164_t0` (16×4-Validierung), `c324_*` (32×4 $t'=0$, Hg, Chung), `jos/` (Josephson), `b2/` |
| Block-MC d-Welle | `data/dwmc/bm<L>b<b>_T<T>.json` |
| Plots | `plots/` |

## Konventionen in Kürze

- Gitter immer Länge × Breite; in den Programmen ist `Lx` die erste Zahl.
- $A$ = Peierls-Phase pro Bindung (Elektronenphase), Paarphase $2A$. $E(A)-E(0)=2N\rho A^2$, Strom $\rho=\langle J\rangle/(4NA)$,
  KT-Kriterium $\rho(T)=2T/\pi$.
- `--phx`/`--phy` = $\pi$ heißt antiperiodischer Rand (APBC) in dieser Richtung.
- Diamagnetische Schranke: $-\sum_b D_b^2\langle h_b\rangle/(4N)$ über alle Bindungen ($t$, $t'$, $t''$). `kin_x` in den JSONs ist nur der nn-Anteil.
| `g1212_…`, `q1212_…` | 12×12 APBC/APBC Hg U=8 (data/nqs/q1212, 5090: v5090/): `g1212_m1_{seed,trs,trf}` Startvergleich, `g1212_A0(b)` Grundzustand 64+64; QP `q1212_addAN` (qK 2,5), `addN` (3,3, Knoten), `addANp` (5,2, C4-Partner), `addAN2` (2,6), `remT` (64+63, qK 2,4); `v2test/` 6×6-U=0-Test des QP-Impulses; Fit code/qp_fit1212.py |
