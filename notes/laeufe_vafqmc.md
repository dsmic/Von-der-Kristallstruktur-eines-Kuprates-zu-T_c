# Index der VAFQMC-Läufe

Von Hand gepflegt (`code/make_run_index.py` erfasst nur NQS-Läufe). Methode und Arbeitsablauf: `tutorial_vafqmc.md`;
Ergebnisse Xu-Punkt: `ergebnisse_xu_punkt.md`; Einzelheiten zu jedem Lauf im Logbuch `projekt_hg1201.md` (Datum in der letzten Spalte).
Code-Stand aller Läufe bis 21.12.2026: Git-Tag `vafqmc-produktion-2026-12` (Commit `490668c`; Archiv-Historie, s. `betrieb.md`).

Namenskonvention der Dateien in `data/nqs/<dir>/run/`: `<tag>.pkl` Parameter (Eingabe für `--init`), `<tag>.json` Ergebnisse,
`<tag>.out` Log; Auswertungen heißen `<tag>_ev`, `_pair`, `_rho`, `_rhoa` (nur Auswertung, `--iters 0`). Bei Twist-Serien
steht der Twist im Namen: `xb_0.222_0.062` = $\theta/2\pi = (0.222, 0.062)$. Energien: E/N (Fehler); bei projizierten
BCS-Zuständen ist E = ⟨H⟩ bei N0. „kan.“ = kanonischer Slater-Ansatz `--mf`, „BCS“ = `--nambu --nproj 16 --mu_center 0.1`.

## Frühe Tests (bis 13.12., vafqmc/, Sorella-Ansatz --mf, SR)

| Name | Cluster | Teilchen | U | Modell | A | τ / n | it | Ergebnis | Ort |
|---|---|---|---|---|---|---|---|---|---|
|---|---|---|---|---|---|---|---|---|---|
| mc48_t0.375/0.5/0.625 | 4×8 | 14+14 | 8 | t′=0 | 0 | n=8τ, phibreak 0.3 | 400 | −24.195(4) / −24.231(6) / −24.269(7) | Box runmf48c.sh |
| mc126_t0.5 | 12×6 | 30+30 | 8 | Hg APBC-x | 0 | 0.5 / 4 | 300 | −62.045(36) (f64: −62.115(74)) | Box runmf126.sh |
| mc126x_t0.5 | 12×6 | 30+30 | 8 | Hg APBC-x | 0.05 | 0.5 / 4 | +100 | ρ 0.1114(5), E −61.987(31) | Box runmf126.sh |
| mc126_t0.375 | 12×6 | 30+30 | 8 | Hg APBC-x | 0 | 0.375 / 3 | 300 | −62.066(23) | Box runmf126.sh |
| mc126x_t0.375 | 12×6 | 30+30 | 8 | Hg APBC-x | 0.05 | 0.375 / 3 | +100 | ρ 0.1111(6), E −62.069(29) | Box runmf126.sh |
| nb44_mu*, cb44 | 4×4 APBC-x | GC / 6+6 | 8 | t′=0 | 0 | 0.5 / 3 | 200 | BCS μ 0.5: N 12.00, H −15.564(15); kanonisch −15.624(15) | i9 runnb44.sh |

## Hg-Parameter (U 8, t′ −0.19, t″ 0.18), kanonisch, 14.–18.12.

| Verzeichnis | Läufe | Cluster / Zustand | Ergebnis (E/N, ⟨s⟩, ρ_x/ρ_y lokal) | Status / Datum |
|---|---|---|---|---|
| `v5070/run` | `hg1616_prod_s1..3`, `hg1616_prod_final` | 16×16 107+107 PBC homogen | −0.85022(25), 0.29, ρ 0.120/0.121 | Produktion Hg 16×16, 17.12. |
| `v5070/run` | `hg1616_st16(_rhoa)` | 16×16 Streifen P 16 | −0.84607(22), 0.78, ρ 0.060/0.082 | über homogen, 17.12. |
| `v5070/run` | `ra_mc126_t05/_t0375`, `mc126B` | 12×6 30+30 APBC-x | −0.86218(32), ρ 0.112/0.116; mc126B (anderer Start) E/N −0.794, ⟨s⟩ 0.04: schlecht | 17.12. |
| `v5070/run` | `s86_homB`, `s86_noafB`, `ra_s86_*` | 8×6 20+20 APBC-xy, mit/ohne AF | AF ρ 0.078/0.085–0.093; spinsymm. ρ 0.115–0.121/0.08–0.10 | AF drückt ρ um 35 %, 16./17.12. |
| `v5070/run` | `ra_v168_hom` | 16×8 54+54 APBC-y | −0.84017(34), ρ 0.062/0.090 | 17.12. |
| `v3060b/run` | `hg1616_D25(_rhoa)` | 16×16 homogen, anderer φ-Zweig (D0 0.25) | −0.85015(43), 0.37, ρ 0.123/0.125 | bester homogener Zweig, 18.12. |
| `v3060b/run` | `hg1616_st8(_rhoa)`, `hg1616_st8B(_rhoa)` | 16×16 Streifen P 8, zwei Zweige | −0.84863(26) / −0.84880(39), ρ 0.080/0.097 bzw. 0.107/0.113 | 0.36–0.39 über homogen, 18.12. |
| `v3060b/run` | `rq_hg1616_prod`, `pr_hg1616_prod` | 16×16 homogen: transversal (`rq`), P_d (`pr`) | ρ_T 0.052/0.044 (m 1) | 18.12. |
| `v3060b/run` | `v168_A/B(_rhoa)`, `pr_v168_*` | 16×8 zwei Starts | A −0.83915(66) ρ 0.109/0.139; B ⟨s⟩ 0.13 | 18.12. |
| `box1218` | `hg1616_hom(2,3)(_rhoa)`, `rq_v168_A/B` | 16×16 homogen (Startzweig); 16×8 transversal | hom3 −0.84833(29), ρ 0.102/0.102; v168 ρ_T 0.052/0.10 | 18.12. |
| `v3090/run` | `v168_hom`, `v168_st8x`, `v168x(a)_hom` | 16×8 homogen, Streifen P 8, Twist 0.05 | hom −0.84038(37); st8x −0.83179(12); `v168x_hom` ρ_x −0.138 **ungültig** (φ_MF springt auf anderen Ast), `v168xa_hom` 0.110 | 17.12. |
| `v3080b/run` | `v168_hom`, `v168h2_hom`, `v168ya_ev` | 16×8 homogen (dieselben Werte wie v3090), Varianz, Twist y | ya rho_slope 0.131 | 17.12. |
| `box1219` | `nb126`, `nbs_d0.0..0.2` | 12×6 BCS großkanonisch, Δ0-Scan | Ω/N; Paarung nicht bevorzugt (s. `vafqmc_bcs_12x6.md`) | 19.12. |

## Benchmark t′ = 0, 16×16 (Sorella/varbench), 17./18.12.

| Verzeichnis | Läufe | Zustand | Ergebnis | Status |
|---|---|---|---|---|
| `v3080b/run`, `v4080/run` | `v1616_st16` | 16×16 112+112 PBC U 8, Streifen P 16 (gelernt: Ladungsperiode 8) | −0.75803(9) (Sorella −0.75865), ⟨s⟩ 0.84 | Referenz, 17.12. |
| `v3080b/run` | `v1616xa`, `v1616ya` | Twist A 0.025 x / y, nachtrainiert | xa rho_slope 0.019; **ya ungültig** (Orbitalauswahl gesprungen) | 17./18.12. |
| `v4080/run` | `v1616_rhoa`, `v1616xa0_ev` | feste Parameter: ρ lokal / Twist ohne Nachtraining | ρ 0.018/0.019; 0.0178 | θ(A)-Test, 18.12. |

## Roth-Modell (U 4, t′ 0, 12×12), 19./20.12. — Ergebnis: Schaleneffekt, keine Supraleitung

| Verzeichnis | Läufe | Zustand | Ergebnis | Status |
|---|---|---|---|---|
| `v3080c/run` | `roth_d0.2`, `roth_d0.5` (+`_pair`, `_rho`) | 60+60 PBC (offene Schale), BCS, Δ0-Start 0.2/0.5 | −1.07816(11), ρ 0.152–0.154, ρ_T 0.0055 | Δ0 trainiert auf 0.02 = Schalenpaarung |
| `v3080c/run` | `roth_free` (+`_pair`, `_rho`) | Δ0 0.02 fest (ungepaarte Kalibrierung) | −1.07669(24), ρ 0.160, ρ_T 0.0058, Plateau 2× SC | entlarvt Schaleneffekt |
| `box_roth` | `rst12(_ev)`, `rst12B(_ev)` | kanonische Streifen P 12, zwei Zweige | −1.07756(21) / −1.07801(21), ⟨s⟩ 1.0 | entartet mit SC innerhalb 0.0001 |
| `v3080d/run` | `cs_can` (+`_pair`, `_rho`) | 58+58 APBC-x (geschlossene Schale), kanonisch | −1.09464(17)/−1.09488(19), ⟨s⟩ 0.995, ρ 0.142/0.156, ρ_T −0.043/+0.007 | Referenz geschlossene Schale |
| `v3080d/run` | `cs_c2n_ev` | Umrechnung kan. → BCS, umgewichtet | ⟨s⟩ 0.002 | **ungültig** (vor `--psample`) |
| `box_cs` | `cs_sc`, `cs_free`, `smoke*` | BCS 58+58 ohne Zentrierung | ⟨s⟩ → 0 | **fehlgeschlagen** (μ-Drift), nur .out/.pkl |
| `box_ps` | `c2n_sc`, `c2n_free` (+`_pair`, `_rho`) | 58+58 BCS aus kan. Optimum, Paarung frei / fest | c2n_sc −1.09519(30)/−1.09472(20), Δ0 → 0.008 | **kein Paarungsgewinn** |
| `box_ps` | `bcs_sc` (+`_pair`, `_rho`) | BCS frischer Start | −0.969 | verworfen (hängen geblieben) |
| `box_ps` | `ps_m14_q8/_q16`, `rw_m0`, `rw_m-1.1` | Technik-Test: kan. Optimum in Nambu umgerechnet (`cs_c2n_m*.pkl`, Propagator-μ im Namen), projiziertes Sampling vs. Umgewichtung | psample ⟨s⟩ 0.999 (Nq 8 und 16 gleich, E/N −1.0945(7)); Umgewichtung ⟨s⟩ 0.002 (μ 0) bzw. 0.30 (μ −1.1) | 20.12., Anlass für `--psample`/`--mu_center` |

## Positivkontrolle attraktiv 8×8 (U −4, 28+28), 20.12.

| Verzeichnis | Läufe | Zustand | Ergebnis | Status |
|---|---|---|---|---|
| `v3060t/run` | `pc_s<θ>_n0/_n1` | BCS projiziert, feste Parameter, Twist θ_x/2π 0…0.45 (−0.5), Windung 0/1 | E(θ) zwei gespiegelte Parabeln, Kreuzung bei π/2 (h/2e), ρ_s ≈ 0.14 | gültig |
| `v3060t/run` | `pc_rho0` | ρ lokal bei θ = 0 | ρ 0.164/0.164 | gültig |
| `v3060t/run` | `pc_free_s*` | freies Ensemble | E nan / ⟨s⟩ 0 | **ungültig**, ignorieren |

## Xu-Punkt (U 8, t′ −0.2, t″ 0, δ 1/8), 20./21.12. — Übersicht: `ergebnisse_xu_punkt.md`

| Verzeichnis | Läufe | Zustand | Ergebnis | Status |
|---|---|---|---|---|
| `v3060t/run` | `xc`, `xc_ev` | 12×12 63+63 PBC kanonisch homogen | −0.73447(80), ⟨s⟩ 0.49 | Referenz |
| `v3060t/run` | `xht`, `xht_ev` | 12×12 kanonisch, y-Twist A 0.068068 (θ_y = 2π·0.13) | −0.73436(66) | Referenz für Streifen |
| `v3060t/run` | `xb` (Training bei (0.222, 0.062)), `xb_<tw>` (10 Twists, `--pair`), `xbr_<tw>` (`--rho_a`) | 12×12 BCS projiziert | Mittel −0.7425, Plateau 0.00307(6), ρ 0.061/0.060 | Hauptergebnis |
| `v3060t/run` | `xn_<tw>` (10, `--pair`), `xnr_<tw>` (4, `--rho_a`) | 12×12 Normalzustand (Δ 0, μ0 je Twist in der Lücke) | Mittel −0.7359, Plateau 0.00005, ρ 0.067/0.067 | Vergleich |
| `vtrans/run` | `xbT_<tw>`, `xnT_<tw>` (je 10) | 12×12 transversal `--rho_q 1 --rho_q_only` | ρ_T BCS +0.0153(20)/+0.0139(23), normal −0.0033(9)/−0.0031(7) | Meißner-Test 21.12. |
| `v3060t/run` | `xs12`, `xs12_ev` | 12×12 Streifen P 12 ohne Twist | −0.73119(29) | **ungültig** (±k_y entartet, Lücke 0) |
| `v3060t/run` | `xs12t`, `xs12t_ev` | 12×12 Streifen P 12, y-Twist 0.13 (kan., adiabatische Orbitale) | −0.74032(38), rho_slope 0.045 | gültig |
| `v3090x/run` | `xsn(_ev)`, `xsr` | 12×12 Streifen P 12 im Nambu-Pfad, Δ 0, Twist (0, 0.13) | −0.74056(38), ρ 0.013/0.020 | gültig |
| `v3090x/run` | `xsb(_ev)`, `xsbr` | 12×12 Streifen + Paarung | −0.74163(47)/−0.74190(49), Plateau ≈ 0.0013, ρ 0.018/0.024 | gültig |
| `v3090x/run` | `xhr` | 12×12 homogen kan. → Nambu, Twist (0, 0.13) | ρ 0.072/0.072 | gültig |
| `v3090x/run` | `yc`, `yc_ev` | 16×8 56+56 APBC-y kanonisch | −0.73082(140) | Referenz |
| `v3090x/run` | `yb` (Training bei (0.094, 0.074)), `yb_<tw>` (10), `ybr_<tw>` (10) | 16×8 BCS projiziert | ΔE/N −0.0027(20), Plateau 0.00118(12), ρ 0.065/0.063, ⟨s⟩ 0.03–0.05 | gültig, Vorzeichen schwach |
| `v3090x/run` | `yb_0.25_0.167_nocenter` | wie oben ohne `--mu_center` in der Auswertung | ⟨s⟩ 0.011 | Beleg: Zentrierung nötig |
| `v3090x/run` | `dA`, `dB`, `dC` | 16×8 Vorzeichen-Diagnose am Twist (0.25, 0.167): Umgewichtung / `--psample` / Propagator-Δ 0 | ⟨s⟩ 0.035 / 0.056 / 0.044 | Vorzeichen intrinsisch |
| `v3090x/run` | `yn_<tw>` (10), `ynr_<tw>` (4) | 16×8 Normalzustand | Plateau 0.00013, ρ 0.069/0.072 | Vergleich |
| `v3090x/run` | `yhr` | 16×8 homogen kan. → Nambu, Twist (0, −0.5) | ρ 0.070/0.069 | gültig |
| `v3090x/run` | `ys16(_ev)`, `ys16r` | 16×8 Streifen Spinperiode 16 (gefüllt) | −0.73516(33), ρ 0.008/0.010 | gültig |
| `v3090x/run` | `ys8(_ev)`, `ys8r`, `ysn_ev` | 16×8 Streifen Spinperiode 8 (halb gefüllt) | −0.74711(43) (Nambu −0.74687(32)), ρ −0.003/0.026 | bester 16×8-Zustand |
| `v3090x/run` | `ysb(_ev)` | 16×8 Streifen P 8 + Paarung | −0.74668(42), Plateau ≈ 0.0002 | kein Paarungsgewinn |
| `box_ysb` | `ysbr`, `ysnr` | 16×8 Streifen P 8 mit / ohne Paarung, lokal + transversal | −0.74734(39) / −0.74693(31), ρ 0.001/0.030 bzw. −0.003/0.026, ρ_T 0.0006/0.0292 bzw. −0.0011/0.0272 | gültig, 22.12. |
| `box_ysb` | `xsbT`, `xsnT` | 12×12 Streifen P 12 mit / ohne Paarung, transversal, Twist (0, 0.13) | ρ_T −0.0011(5)/0.0046(8) bzw. −0.0039(7)/0.0057(5) | gültig, 22.12. |
| `box_elong`, `v3060c/run` | `el_24x6_*`, `el2_24x6_*` (12 Blöcke), `en_24x6_*` | 24×6, xb projiziert / ungepaart, Strom entlang y, q = 2π/24 | ρ_T +0.0263(28), ρ 0.0647(23) / −0.0005(29), 0.0665(23) | gültig, 22.12. |
| `box_gc` | `gr_24x6_*` (8 Blöcke) | dasselbe ohne Teilchenzahlprojektion (`gc_rho.sh`) | ρ_T +0.0265(21), ρ 0.0626(11) | gültig, 23.12. |
| `v3060c/run` | `el_24x8_*` (10 Blöcke), `en_24x8_*` (5 Twists) | 24×8, xb projiziert / ungepaart | ρ_T +0.0254(41), ρ 0.0658(21) / +0.0024(22), 0.0671(33) | gültig, 23.12. |
| `v3060d/run` | `gr_24x8_*` (8 Blöcke) | ohne Projektion; Runde 2: Block (0, 0) mit `--flipavg`, die anderen mit `--phase 0.25` | ρ_T +0.0267(28), ρ 0.0653(14) ohne `gr_24x8_-0.5_-0.5_1` | gültig; dieser eine Block durch Ausreißer unbrauchbar |
| `v3060d/run` | `xcA*`, `xcB*`, `xcC*` | 12×12 ungepaarte Kontrollzustände, 10 Twists, xcA auch `--rho_a` (4 Twists) | −0.7375(4) / −0.7390(6) / −0.7381(24), ρ 0.0631(9) | gültig, 23.12. |
| `v3060d/run` | `xsbn` | 12×12 Streifen, gepaarte Parameter `xsb`, Paarung entfernt, Twist (0, 0.13) | −0.74180(23) gegen gepaart −0.74159(28) | kein Paarungsgewinn, 24.12. |
| `v3060d/run` | `xb_013` | 12×12 homogen gepaart am Twist des Streifens | −0.7435(12) | gültig, 24.12. |
| `v3060d/run` | `s16_sn`, `s16_sb`, `s16_p8`, `s16_p16`, `s16_b`, `s16_hA`, `s16_hC` | 16×16 112+112 APBC/APBC, übernommene Parameter: Streifen ungepaart / gepaart, Streifenperioden, homogen gepaart / ungepaart | halb gefüllter Streifen −0.7438(2) / −0.7434(4), gefüllt −0.7384(2), homogen gepaart −0.744(3) (⟨s⟩ 0.10, auf N 224 korrigiert), ungepaart −0.7358(13) | Bestandsaufnahme, 24.12. |
| `v3060d/run` | `tx025`, `tx0375(b)`, `tx050(b)` (+`_ev`) | 12×12 Xu PBC ungepaart, ρ gegen τ | 0.0745(5) / 0.0765(3) / 0.074(2) | gültig; `tx0625*`, `tx075*` sind Platzhalter (kein Vorzeichen) |
| `box_tau` | `th025`, `th0375`, `th050(b)`; `t8x025`, `t8x0375`, `t8x050(b)` | 12×12 Hg 63+63 PBC; 8×8 Xu 28+28 APBC/APBC, ρ gegen τ | 0.089(1) / 0.092(1) / 0.084(3); 0.0580(3) / 0.0530(3) / 0.0516(4) | gültig, 24.12. |

## Exakter Vergleich 4×4 (7+7, U 8), 23./24.12. — `tutorial_steifigkeit.md`, Abschnitt 11

| Verzeichnis | Läufe | Zustand | Ergebnis | Status |
|---|---|---|---|---|
| `data/ed/hg44` | `tw_*`, `xu77_*`, `hg77_*`, `cur_*` | exakt, Xu- und Hg-Hüpfterme, mehrere Twists; Stromspektrum | `code/ref/check44.json` | Referenz |
| `i9_hg44` | `v<s>_t<τ>*` | VAFQMC ungepaart, bei PBC trainiert, auf die Twists übernommen | ρ im Mittel 9–81 % zu hoch | gültig |
| `i9_hg44`, `box_v44` | `r<s>_t<τ>_<tw>` | an jedem Twist nachtrainiert (Box: nur τ 1.0, zur Kontrolle) | ρ im Mittel 15–62 % zu hoch | gültig |
| `box_hg44` | NQS | PBC und Feld A 0.1 | ρ +50 % (Xu), +4 % (Hg) | gültig |

## Cluster-DMFT (2×2), 25./26.12. — `tutorial_cluster_dmft.md`

| Verzeichnis | Läufe | Zustand | Ergebnis | Status |
|---|---|---|---|---|
| `data/cdmft` | 16 Badzustände, unser Fit und Fit von Wang et al., Dotierung 0.125 und 0.16; `dca/` mit DCA | i9, exakte Diagonalisierung | `code/ref/cdmft.json` | gültig |
| `v3060f/run` | `*_b24*`, `dca_*_b24` | 24 Badzustände auf der GPU, Cellular DMFT und DCA | `code/ref/cdmft.json` | gültig |

Startskripte jeweils im Verzeichnis (`job*.sh`, `next*.sh`, `run*.sh`), versioniert als Kopie in `code/runs/<Verzeichnis>/`; Hilfsskripte `code/can2nambu.py` (kan. → Nambu, `TWIST`-Umgebungsvariable)
und `code/mu_twists.py` (μ0 je Twist).
