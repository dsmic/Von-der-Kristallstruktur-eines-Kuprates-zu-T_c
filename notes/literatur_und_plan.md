# Literaturcheck T_c(U, n), Codewahl, erster Validierungslauf

Stand 2026-11-19. Alles mit „gelesen“ ist im PDF in `pdfs/` nachgeprüft.

## 1. Literatur

### Geprüfte Zitate aus INFO.md

| Zitat (INFO.md) | Status | PDF |
|---|---|---|
| Scalettar et al., PRL 62, 1407 (1989) | **korrekt** (Titel „Phase diagram of the two-dimensional negative-U Hubbard model“, DOI 10.1103/PhysRevLett.62.1407). Nicht auf arXiv, nur Abstract gesehen. | – |
| Moreo & Scalapino, PRL 66, 946 (1991) | **korrekt** (Titel „Two-dimensional negative-U Hubbard model“). Nicht auf arXiv. Ihren Wert T_c = 0,045 (n=0,5, U=−4) zitiert Paiva 2004; dort wird er als ~3× zu niedrig verworfen. | – |
| Paiva, dos Santos, Scalettar, Denteneer, PRB 69, 184501 (2004) | **korrekt**, gelesen | `cond-mat_0403397_…` |
| Trivedi & Randeria, PRL 75, 312 (1995) | **korrekt** (DOI bestätigt). Titel: „Deviations from Fermi-liquid behavior above T_c in 2D short coherence length superconductors“. Abstract gelesen: Pseudogap in N(0), χ_s folgt N(0), Kompressibilität T-unabhängig. | `cond-mat_9411121_…` |
| Fontenele et al., PRB (2022), BCS–BEC | **existiert**, arXiv:2201.02156, gelesen. Zeitschriftenangabe (Band/Seite) **nicht verifiziert**. | `2201.02156_…` |

Zusätzlich gefunden und relevant:

- Randeria, Trivedi, Moreo, Scalettar, PRL 69, 2001 (1992): Pairing und Spinlücke im Normalzustand. Das ist das eigentliche Pseudogap-Original. Nicht auf arXiv.
- Paiva, Scalettar, Randeria, Trivedi, PRL 104, 066406 (2010), arXiv:0906.2141. Enthält T_c(U) bei n=0,7 und T* (Paarbildung). Gelesen (Ausschnitte).
- Assaad, Hanke, Scalapino, PRB 49, 4327 (1994), arXiv:cond-mat/9310025: dρ_s/dT im attraktiven Hubbard-Modell.
- Fontenele et al., arXiv:2503.06753 (2025), mit t′. Laut Suchergebnis in PRB erschienen, DOI 10.1103/tgs1-r698 (nicht nachgeprüft).
- **Y.-Y. He, Chin. Phys. Lett. 43, 080703 (2026)**, arXiv:2505.17411. AFQMC bis **64×64**, T_BKT aus der Skalierung des Kondensatanteils. Gelesen (Ausschnitte). Wichtigste neue Referenz.
- Du, Sun, Xie, He, arXiv:2610.06319 (Okt. 2026): Grundzustand, Paarordnung und Kondensatanteil über den ganzen Crossover (U=2…12, n=0,25…1). Nur Abstract gelesen. Gute Benchmark-Daten für E und Doppelbesetzung.
- Romare et al., PRB 114, 204506 (2026), arXiv:2604.13161: DQMC-T_c an Van-Hove-Singularitäten. Nicht gelesen.

### Was die Arbeiten tatsächlich über T_c sagen

**Paiva 2004** (U=−4, n=0,5, L bis 18, Δτ=0,125):

- Aus der Helizitätsmodul-Kreuzung mit 2T/π: T_c = 0,14 ± 0,02.
- Aus der PRG-Analyse von P_s: β_c = 7,5 ± 0,25, also T_c ≈ 0,133.
- Aus dem KT-Datenkollaps: T_c = 0,13, A = 0,1.
- Die Werte von Moreo–Scalapino (T_c = 0,045) passen nicht.

**Fontenele 2022**, Tabelle I (T_c in Einheiten von t, meist L = 14–16):

| n \ \|U\| | 3 | 4 | 5 | 6 | 8 |
|---|---|---|---|---|---|
| 0,20 | 0,061 | 0,077 | 0,091 | 0,089 | 0,077 |
| 0,35 | 0,067 | 0,106 | 0,130 | 0,128 | 0,11 |
| 0,50 | 0,079 | 0,133 | 0,152 | 0,153 | 0,130 |
| 0,70 | 0,105 | 0,149 | 0,164 | 0,161 | 0,139 |
| 0,87 | 0,114 | 0,152 | 0,164 | 0,157 | 0,137 |

- Laut Abstract liegt das Maximum bei T_c ≈ 0,16 t für |U| ≈ 5 ± 1 und n ≈ 0,79 ± 0,09.
- Für U=−5, n=0,5 kommen Datenkollaps (0,152(2)) und HM-Kreuzung (0,150 ± 0,003) überein.
- Die Tabelle enthält außerdem T_p (Maximum von χ_s) und T_d. Das ist direkt nützlich für Frage 3 (Pseudogap).

**Paiva 2010:** Maximum T_c ≃ 0,2 t bei n=0,7, |U|≈5, mit L=10. ρ_s kommt dort nur aus dem *transversalen* Strom-Strom-Korrelator. Der Wert liegt deutlich über Fontenele (0,164). Vermutlich liegt das am Schätzer und an L=10; das ist meine Vermutung, nicht geprüft.

**He 2026** (AFQMC, U=−4, n≈0,80, L=8…64):

- T_BKT = 0,1420(7) aus dem Kondensatanteil; andere Varianten geben 0,141–0,143.
- Wichtig: Der on-site-Paarkorrelator ⟨Δ²⟩ erreicht das asymptotische Skalierungsverhalten erst ab L ≥ 32. Mit L ≤ 20 erhält man daraus 0,12–0,13, also >10 % zu tief.
- Fontenele (HM, L=14–16) gibt bei U=−4: 0,149 (n=0,7) und 0,152 (n=0,87). Das ist etwa 5 % über He.
- Die systematische Unsicherheit der DQMC-Literatur liegt also bei grob ±5–10 %.

**Fazit zur Behauptung in INFO.md** („Max T_c bei |U| ≈ 4–6 t, T_c ~ 0,1–0,15 t“):

- Die Lage stimmt: |U| ≈ 5 ± 1.
- Der Wert ist etwas höher als angenommen: T_c^max ≈ 0,15–0,16 t, bei n ≈ 0,7–0,9.

### Konvention für ρ_s (Faktor 4 aus INFO.md)

Paiva und Fontenele verwenden:

  ρ_s = D_s/(4π e²) = ¼ (Λ_L − Λ_T),   KT-Kriterium: ρ_s(T_c⁻) = 2T_c/π,

also **Λ_L − Λ_T = 8T_c/π**.

- Λ_xx enthält dabei die Summe über beide Spins; der Strom ist j_x = it Σ_σ(c†_{l+x}c_l − h.c.).
- Der Faktor ¼ ist genau die Paarladung 2: Die Paarphase ist θ = 2φ.
- Für den Vergleich mit harten Bosonen (Phase θ, Hüpfen t_b) ist das also die richtige Normierung. Am Code prüfen wir das bei U=0 und gegen ED (siehe unten).

## 2. Codewahl: Empfehlung SmoQyDQMC.jl

Geprüft am geklonten Repo (v2.0.14, letzter Commit 2026-11-03):

- `HubbardDensityHirschHST` entkoppelt im Dichtekanal. Für U ≤ 0 ist α reell, also gibt es kein Vorzeichenproblem und keine komplexe Arithmetik.
- Messungen `current` (pro Hopping-ID), `pair`, `density`, `spin_z` usw. sind vorhanden. Sie sind wahlweise zeitaufgelöst, τ-integriert und impulsaufgelöst. Λ_xx(q, ω=0) erhält man direkt als τ-integrierte Korrelation im Impulsraum.
- Ein fertiges Tutorial für **Dichteregelung** gibt es (MuTuner, n fest statt μ). Ebenso Checkpointing und MPI.
- Julia 1.11.5 ist hier installiert, gfortran 15 ebenfalls.

Ein fertiges ρ_s-Beispiel habe ich im Repo nicht gefunden. ρ_s = ¼(Λ_L − Λ_T) müssen wir selbst aus den Ausgabedateien bilden. Das ist ein kleines Nachbearbeitungs-Skript.

Gegen die Alternativen:

- **ALF:** ausgereift und sehr allgemein. Ob das eingebaute Hubbard-Modell U<0 im Ladungskanal reell entkoppelt und ob es eine Strom-Strom-Observable mitbringt, habe ich *nicht* verifiziert. Mein Eindruck aus dem Gedächtnis: eher nein, man würde eigene Observablen in Fortran schreiben. Mehr Einarbeitung.
- **QUEST:** Daraus stammt historisch die Linie der Paiva/Scalettar-Gruppe. Soweit ich weiß, wird es kaum noch gepflegt (aus dem Gedächtnis, nicht geprüft).
- **Eigenbau (numba):** lehrreich, aber Stabilisierung, Green-Funktionen mit Zeitversatz und Strom-Strom-Korrelatoren sind genau die Stellen, an denen Fehler passieren. Lohnt sich erst, wenn wir etwas brauchen, das SmoQy nicht kann.
- **Langfristig:** Für große L wäre He's AFQMC-Ansatz (Kondensatanteil, L bis 64) der Goldstandard. Das ist aber kein öffentlich bequemer Code (nicht geprüft).

Kosten-Schätzung (grob): DQMC ~ N³·L_τ pro Sweep.

- L=12, β=10, Δτ=0,1: etwa 0,1–0,5 s pro Sweep auf einem Kern, plus zeitaufgelöste Messungen.
- Mit 24 Threads, parallel über T-Punkte: L ≤ 14 über Nacht realistisch, L=16–18 wird zäh.

## 3. Erster Validierungslauf (Vorschlag)

**Stufe 0 – U=0, Minuten.** L=4 und 8, β=4, μ=−0,5.

- SmoQy gegen exakte freie Fermionen (Python, trivial): ⟨n⟩, kinetische Energie ⟨−k_x⟩, Λ_xx(q, ω=0).
- Zweck: Vorzeichen und Normierung des `current`-Korrelators festnageln, insbesondere die Spinsumme, den Faktor t und eine eventuelle 1/N-Normierung.
- Prüfen, dass Λ_L(q_x→0) ≈ ⟨−k_x⟩ gilt (f-Summenregel). Das testet die ganze ρ_s-Kette.

**Stufe 1 – Wechselwirkung gegen ED, Minuten bis eine Stunde.**

- Gitter 3×3 (oder 4×2), U=−4, μ fest, β = 2 und 4.
- Großkanonische ED in Python nach (N↑, N↓)-Sektoren. Der größte Sektor hat 126² ≈ 16 000 Zustände, das ist voll diagonalisierbar.
- Verglichen werden: ⟨n⟩, E, Doppelbesetzung, P_s, Λ_xx(q, ω=0) über die Lehmann-Darstellung.
- In DQMC Δτ = 0,1 und 0,05, um den Trotter-Fehler zu sehen.

**Stufe 2 – Literatur reproduzieren, eine Nacht.**

- U=−4 (oder −5), n=0,5 mit Dichteregelung, L = 8, 10, 12.
- T = 0,10 … 0,22 in ~8 Schritten, Δτ = 0,1.
- Gemessen werden ρ_s(T) und P_s(β).
- Ziel: Die Kreuzung von ρ_s mit 2T/π liegt bei 0,133(2) (U=−4) bzw. 0,150(3) (U=−5), wie bei Fontenele/Paiva. Zusätzlich P_s(β, L) gegen Paiva 2004, Fig. 1, grob verglichen.
- Wenn das passt, steht die Pipeline. Dann folgt die KT-Auswertung (Weber–Minnhagen) wie im Bosonen-Projekt.

## 4. Validierung (durchgeführt 2026-11-19)

### Stufe 0: U=0, SmoQyDQMC gegen exakte freie Fermionen (`code/free_ref.py`)

4×4, β=4, μ=−0,5, Δτ=0,05. Übereinstimmung auf 10⁻⁵ bis 10⁻⁷, der Rest ist Quadraturfehler der τ-Integration. Festgelegte Konventionen (`code/smoqy_read.py`):

- `integrated/current`, Impulsraum, HOPPING_ID (1,1), K_1 = q_x: das ist **genau Λ_xx(q, ω=0) wie bei Paiva 2004** (Spinsumme, pro Platz).
  - Also ρ_s = ¼[Λ(2π/L, 0) − Λ(0, 2π/L)].
  - Λ_L = ⟨−k_x⟩ gilt (f-Summenregel).
- `pair`, equal-time, q=0: das ist ⟨ΔΔ†⟩/N. Daraus **P_s(Paiva) = 2·pair − (1 − n)**.
- `spin_z`, integrated, q=0: das ist χ_s mit S^z = (n↑ − n↓)/2.
- Gitter mit Länge 2 in einer Richtung: SmoQy setzt dort *eine* Bindung mit t, addiert also nicht zwei.
  - Strom- und Hüpfmessungen sind in dieser Richtung doppelt gezählt und damit unbrauchbar.
  - Für ρ_s also immer Lx, Ly ≥ 4 verwenden.

### Stufe 1: U=−4, SmoQyDQMC gegen ED (`code/ed_ahm.py`, NetKet-Operatoren)

4×2, μ=−0,5, β = 1, 2, 4, Δτ = 0,1 und 0,05, je 40 000 Messungen. Vergleich in `data/stage1/compare.txt`.

- Vorzeichen immer +1.
- In ED gilt Λ_L = ⟨−k_x⟩ auch bei U ≠ 0 exakt.

| | χ²/dof (24 Werte: n, docc, kin_x, P_s, χ_s, Λ_L, Λ_T, ρ_s × 3 β) |
|---|---|
| Δτ = 0,1 | 10,8 (Trotter-Fehler sichtbar, ~1 %) |
| Δτ = 0,05 | 2,0 |
| Extrapolation (4X₀,₀₅ − X₀,₁)/3 | **1,16** |

**Fazit:**

- DQMC und ED stimmen überein, wenn man den O(Δτ²)-Trotter-Fehler berücksichtigt.
- Bei Δτ = 0,1 verschiebt sich ρ_s um ~−0,002. In der Nähe von T_c ist ρ_s ≈ 2T/π ≈ 0,085, das ist also ein Effekt von ~2 %.
- Für Stufe 2 heißt das: Δτ = 0,05 verwenden oder auf Δτ → 0 extrapolieren.
- Laufzeit: 4×2 mit 42 000 Sweeps braucht 2–4 min. Die ED (4×2, 81 Sektoren) brauchte 70 min.

### Stufe 2: T_c bei U=−4, n=0,5 reproduzieren (2026-11-19/20)

**Setup**

- Läufe: `code/stage2_runs.sh`, Daten in `data/stage2/`, Auswertung mit `code/stage2_ana.py`.
- Bild: `data/stage2/stage2.png`.
- Parameter:
  - L = 8, 10, 12;
  - 8 Temperaturen, T = 0,100 … 0,211;
  - Δτ = 0,05;
  - 2000 Thermalisierungs-Sweeps und 60k/40k/20k Messungen.
- μ wird mit MuTuner auf n = 0,500 ± 0,0005 eingestellt; das klappte in allen 24 Läufen.
- Laufzeit: 11,7 h (24 Läufe parallel). L=12 brauchte ≈ 1,7 s pro Sweep.

**Ergebnis:** Die Wahl des ρ_s-Schätzers entscheidet über das Ergebnis.

| Schätzer | L=8 | L=10 | L=12 |
|---|---|---|---|
| ρ_s0 = (⟨−k_x⟩ − Λ_xx(q=0))/4 (gleichförmiger Twist, Helizitätsmodul auf dem Torus) | 0,1334(18) | 0,1359(8) | 0,1348(17) |
| ρ_s = (Λ_xx(q_min,0) − Λ_xx(0,q_min))/4 (transversaler Limes bei q_min = 2π/L) | 0,1184(30) | 0,1230(18) | 0,1202(16) |

- Λ_L(q_min) = ⟨−k_x⟩ gilt auf < 0,001 genau. Der Unterschied zwischen den Schätzern steckt also ganz in Λ_T(q_min) gegenüber Λ(q=0).
- Mit dem q=0-Schätzer stimmen wir mit Fontenele 2022 überein (T_c = 0,133(2)).
- Auch Paivas Fig. 4 passt zu den q=0-Werten: bei T=0,125 und L=10 hat Paiva ≈ 0,102, wir 0,101. Mit q_min ist es dagegen ≈ 0,077.
- Beide Paper schreiben „q_y → 0“. Was sie konkret implementiert haben, ist offen; es ist anhand der Zahlen nur plausibel, dass es q=0 oder etwas Gleichwertiges war.
- Van Hove 2026, App. E, argumentiert, dass auf dem Torus q=0 und der transversale Limes gleich sind. Das Argument ist eine GL-Rechnung ohne Vortices.
- Die Differenz zwischen den beiden Schätzern schrumpft von L=8 bis L=12 *nicht*: bei T=0,125 beträgt sie ≈ 0,022–0,024.
  - Mögliche Ursache: q_min·ξ ist bei L ≤ 12 nicht klein (Nichtlokalität, Pippard-artig). Das ist eine Vermutung.
  - Nur größere L können das klären.
- Freie Fermionen (U=0) zeigen bei L ≤ 16 starke Schaleneffekte in beiden Schätzern, vor allem bei q=0 (bis ±0,08). Bei U=−4 unterdrückt die Lücke diese Effekte weitgehend: oberhalb von T_c liegt ρ_s0 nur bei ≈ 0,00–0,013.
- Die Kreuzungen sind finite-L-Werte. Nach Weber–Minnhagen liegt T_KT darunter. Ein Trend mit L ist bei 8–12 nicht erkennbar.
- P_s L^{−7/4}: Die Kurven kreuzen sich bis β = 10 nicht, L=8 liegt immer oben. Bei L ≤ 12 und U=−4 ist die Paargröße nicht klein gegen L, deshalb ist das als T_c-Kriterium unbrauchbar. Das passt zu He 2026 (L ≤ 20 unterschätzt T_c).

**Konsequenz:** Für T_c(U, n) beide Schätzer mitführen (`smoqy_read.py`: `rho_s0` und `rho_s`). Die Wahl ist ein systematischer Effekt von ~10 % auf T_c bei L ≤ 12. Er ist größer als jeder statistische Fehler.

**Test L=16 (Stufe 2b, fertig 2026-11-21):** `data/stage2b`, `code/stage2b_ana.py`, Bild `data/stage2b/stage2b.png`.

- Läufe: 8 Replikas × 6000 Messungen an T = 0,1449 / 0,1351 / 0,1250. n = 0,500 ± 0,0001.
- Die beiden Schätzer nähern sich an. Die Differenz ρ_s0 − ρ_s(q_min) sinkt von ≈ 0,020–0,025 (L ≤ 12) auf ≈ 0,007.
  - ρ_s0 fällt (Λ(q=0) wächst).
  - ρ_s(q_min) steigt.
  - Die Annäherung erfolgt von beiden Seiten.
- Kreuzungen:
  - q=0: 0,1273(8) (L ≤ 12: 0,133–0,136);
  - q_min: < 0,125, liegt unterhalb des gerechneten T-Bereichs.
- Thermalisierung: Die Mittel über die Replikas zeigen pro Viertel der Messungen keine systematische Drift. Nur der q=0-Schätzer hat einzelne Ausreißer-Bins mit schwerem Verteilungsende.
- Einordnung:
  - Die Kreuzungen wandern mit L nach unten, wie bei KT erwartet: T*(L) > T_KT.
  - Die Übereinstimmung von L ≤ 12 mit Fontenele (0,133) ist daher kein Beleg für konvergiertes T_c.
  - Das passt zu He 2026: Dort liegt Fontenele bei n ≈ 0,8 etwa 5 % über AFQMC. Für n = 0,5 ist das nur eine Analogie.
- P_s/L^{7/4} von L=12 und L=16 ist bei T = 0,125 gleich (0,102 bzw. 0,105) und bei höherem T für L=16 kleiner. Das ist ein Hinweis auf T_KT ≈ 0,125. Wegen der Korrekturen zum Skalenverhalten (siehe oben) ist das nur ein Indiz.
- Weber–Minnhagen-Versuch (2026-11-21, L = 8, 10, 12, 16, A = 1, C frei): Bei allen drei T ist χ²/dof ≥ 9, mit beiden Schätzern.
  - Ursache: πρ_s/2T ist nicht monoton in L, L=10 liegt immer oben. Das sind vermutlich Schaleneffekte.
  - Bei den Bosonen war der L-Bereich 16–128 (Faktor 8) und monoton; hier ist er 8–16 (Faktor 2).
  - Fazit: WM ist mit diesen Daten nicht anwendbar. Abhilfe wären größere L und/oder Twist-Mittelung der Randbedingungen.
- Offen:
  - L=16 bei tieferem T (β ≈ 8,7–9,5), damit die q_min-Kreuzung erfasst wird;
  - Weber–Minnhagen-Fit an Υ(L) = ρ_s0;
  - eventuell L=20 (Kosten ≈ (400/256)³ ≈ 3,8 × L=16).

**Stufe 2c (L=16 bei β = 8,7 und 10, fertig 2026-11-22):** `code/stage2c_runs.sh`, `code/stage2c_ana.py`, Bild `data/stage2b/stage2c.png`.

- Läufe: 8 Replikas × 6000 Messungen. Alle stabil (dG ≤ 6·10⁻⁷), n = 0,500.
- Werte für L=16 (Mittel ± Streuung/√8; Median in Klammern):

  | T | ρ_s0 (q=0) | ρ_s (q_min) | 2T/π |
  |---|---|---|---|
  | 0,1149 | 0,1106(31) [0,107] | 0,0927(10) [0,092] | 0,073 |
  | 0,1000 | 0,1211(31) [0,118] | 0,1063(50) [0,102] | 0,064 |

- Schwere Verteilungsenden in Λ:
  - Einzelne Replikas liegen weit draußen, z. B. β=10, Replika 7 mit Λ(0)/4 = 0,003; Replika 1 mit q_min = 0,139(35).
  - Mittel und Median unterscheiden sich um 0,003–0,005.
- Der Abstand zwischen den Schätzern bei L=16 wächst zu tiefem T wieder: 0,007 bei T=0,125, 0,015–0,018 bei T ≤ 0,115.
  - Bei L ≤ 12 und T=0,1 beträgt er 0,03.
  - ρ_s0 ist bei T=0,1 flach in L (0,122 / 0,125 / 0,119 / 0,121).
  - ρ_s(q_min) steigt bei T=0,1 mit L (0,087 / 0,090 / 0,090 / 0,106).
  - Lesart: q_min = 2π/L ist bei ξ von einigen Gitterabständen nicht klein. Der q_min-Schätzer ist nach unten verzerrt und läuft mit wachsendem L auf ρ_s0 zu.
- Kreuzungen mit 2T/π: unverändert, q=0 bei 0,1273(8), q_min bei 0,1244(5).
- T=0,115: Bei allen L und mit beiden Schätzern gilt πρ_s/2T > 1; mit q_min steigt der Wert von L=12 nach 16 (1,12 → 1,27). Daraus folgt T=0,115 < T_KT.
- Weber–Minnhagen bei 5 Temperaturen:
  - Mit A=1 ist χ²/dof ≥ 6 bei allen T, am kleinsten bei T=0,125.
  - Lässt man A frei, kreuzt A die 1 zwischen T=0,115 (A = 1,2–1,5) und T=0,125 (0,86–0,96). Interpoliert ergibt das ≈ 0,123.
  - Die Fits sind schlecht (χ²/dof 3–27, C oft am Rand). Das ist nur ein Indiz, kein WM-Ergebnis.
- **T_KT = 0,121 ± 0,006** (Bereich 0,115 … 0,127; obere Grenze aus der L=16-Kreuzung).
- **ρ_s(T→0) = 0,13 ± 0,01**:
  - Untergrenze ≈ 0,12 aus ρ_s0(T=0,1), das in L flach ist (ρ_s fällt monoton in T).
  - Obergrenze ⟨−k_x⟩/4 = 0,143.
  - XY-Vergleich: ρ_s(T_KT⁻)/ρ_s(0) = 2·0,121/π / 0,13 ≈ 0,59 (klassisches XY: 0,57).
- **c = T_KT/ρ_s(0) = 0,92 ± 0,09**. Klassisches XY-Modell: 0,893 (aus dem Gedächtnis). Der vorläufige Wert 0,9 ± 0,1 ist damit durch Daten gestützt.
- Für Phase C wichtig: Auf L=8 ist ρ_s0 bei T=0,1 noch nicht gesättigt (0,103 → 0,122 von T=0,115 nach 0,1). Eine NQS-Referenz für den Grundzustand auf 8×8 braucht DQMC bei β ≈ 15–25 auf L=8.

**Stufe 2d (L=8 bei T → 0, n = 0,5, fertig 2026-11-22):** `code/stage2d_runs.sh`, data/stage2d.

- Läufe: β = 12,5 / 15 / 20 / 25, je 4 Replikas × 15000 Messungen. Alle stabil (dG ≤ 10⁻⁷), n = 0,500.
- ρ_s0 (q=0): 0,136(4) / 0,132(3) / 0,134(4) / 0,136(1). Ab β = 12,5 ist der Wert gesättigt.
- **Referenz für Phase C (8×8, n = 0,5, Grundzustand): ρ_s0 = 0,135 ± 0,002.** Die Schranke ⟨−k_x⟩/4 liegt bei 0,141.
- ρ_s(q_min) sättigt bei ≈ 0,09. Das ist der Effekt von endlichem q, keine Referenz.
- Weil ρ_s0 bei T = 0,1 flach in L ist: ρ_s(0) ≈ 0,135 ± 0,005, also **c = 0,121/0,135 = 0,90 ± 0,05**.

**Numerische Stabilität** (geprüft 2026-11-20, `smoqy_read.stability`, in `code/stage2b_ana.py` eingebaut)

- Stufe 2: In allen 24 Läufen ist dG ≤ 7·10⁻⁸ (Schwelle 10⁻⁶), n_stab = 10 durchgehend.
  - Das gespeicherte dG ist SmoQys laufendes Maximum über den ganzen Lauf.
- Stufe 2b (L=16): 1 von 24 Läufen hatte ein einziges Ereignis mit δG = 1,2·10⁻⁶ (β=8,0, Replika 7, zwischen Messung 900 und 1200).
  - Das ist für die Physik irrelevant: Die statistischen Fehler liegen relativ bei ~10⁻³.
  - Die vielen Warnungen im Log sind Wiederholungen desselben Maximums. Mit `update_stabilization_frequency = false` setzt SmoQy δG nicht zurück.
- `run_ahm.jl` steht ab jetzt auf `update_stabilization_frequency = true`, wie im SmoQy-Beispiel `hubbard_holstein_square.jl`. Dann wird n_stab verringert statt nur gewarnt.

## 5. Nebenfrage: Vorzeichenproblem im Konfigurationsraum (2026-11-20)

Code: `code/sign_fock.py` und `code/sign_fock_plot.py`. Daten und Bild: `data/sign_fock.jsonl`, `data/sign_fock.png`.

**Was gerechnet wurde**

- Attraktives Hubbard-Modell auf 4×4 in der Fockbasis.
- Verglichen wird H mit |H|; dort sind alle Nebendiagonalen durch −|H_fi| ersetzt. Das ist dieselbe Frustrationsgröße wie im t-J-Tutorial (Satz S3).

**Ergebnisse**

- Sektor 1+1: Δ = 0 exakt für jedes U. Ein einzelnes Paar kann sich beliebig trennen, ohne dass ein Vorzeichen entsteht, weil es keinen Austausch gleicher Spins gibt.
- Ab 2+2 ist Δ > 0. Bei U=−4 und n=0,5: Δ = 4,9. Für große |U| fällt Δ etwa wie t⁴/|U|³:
  - Das Paarhüpfen in zweiter Ordnung ist vorzeichenfrei, weil die Ordnungsvorzeichen von ↑ und ↓ gleich sind.
  - Frustriert sind erst Geschichten, in denen sich die ↑- und ↓-Permutationen unterscheiden. Das sind Partnertausche zwischen Paaren, also Paaraufbrechen in vierter Ordnung.
- Mittleres Weltlinien-Vorzeichen Z(H)/Z(|H|) bei 2+2:
  - bei β=4: 1·10⁻⁴ (U=0), 8·10⁻⁴ (U=−4), 0,16 (U=−8);
  - bei β=10: ~10⁻¹² (U=0) und 5·10⁻⁹ (U=−4).
- DQMC mit HS-Zerlegung im Dichtekanal hat dagegen exakt Vorzeichen 1. Das Vorzeichenproblem hängt also von der Darstellung ab.

### Versteckte Positivität: Lieb-Test (`code/lieb_W.py`, `data/lieb_W.jsonl`)

**Vorgehen**

- Den ED-Grundzustand (4×4, N↑=N↓) als Matrix W[α,β] über ↑- und ↓-Konfigurationen schreiben, mit allen ↑-Operatoren links.
- Lieb 1989 (aus dem Gedächtnis) sagt für U ≤ 0 voraus: W ist symmetrisch und positiv semidefinit.

**Bei U<0 bestätigt** (2+2, 3+3, 4+4; U = −1, −4, −8)

- 37–48 % der Einträge von W sind negativ. Das ist das Vorzeichenproblem in der Fockbasis.
- Alle Eigenwerte von W sind ≥ 0.
- Das ist die Grundzustandsform von W(s) = (det)² ≥ 0: W = Σ_s w_s φ_s φ_sᵀ.

**Gegenprobe U>0** (2+2, 3+3)

- Die negative Spektralgewichtung ist genau 0,5, denn Spur W = 0 (auf 10⁻¹² genau).
- Ursache: Der Grundzustand ist ungerade unter C4 (Eigenwert −1, d-artig).
- Eine Symmetrie, die ↑ und ↓ gleich als Permutation mit Vorzeichen wirkt, lässt die Spur von W invariant. Ein ungerader Grundzustand hat also Spur = 0 und kann nicht positiv semidefinit sein.
- Das ist ein **Obstruktionstest**: Hat der Grundzustand eine nichttriviale Quantenzahl unter einer Symmetrie, die die positive „Basis“ nur permutiert, dann gibt es keine vorzeichenfreie Darstellung dieses Typs.
- Für das dotierte t-J-Modell ist die ↑/↓-Spiegelform schon strukturell ausgeschlossen, und zwar aus zwei Gründen:
  - W_αα = 0 wegen des Verbots der Doppelbesetzung, also Spur W = 0.
  - Die Variante mit Teilchen-Loch-Transformation braucht N↑ + N↓ = N_s, also halbe Füllung.

### Spiegel-Test für t-J (`code/tj_fock.py`, `data/tj_reflection.jsonl`)

**Aufbau**

- t-J-Modell in derselben Fockbasis wie `sign_fock.py`.
- Kontrolle gegen das t-J-Tutorial (4×4, J=0,4): E(0), E(1) und E(2) stimmen exakt überein, ebenso die dreifache Entartung bei 2 Löchern.
- Kandidat Θ = Spiegelung x → 3−x an den Bindungsmitten × Spinflip × K. Hälften: Spalten {0,1} und {2,3}.

**Undotiert (Heisenberg):** M ist exakt positiv semidefinit, die negative Spektralgewichtung ist 0. Die Reflexionspositivität im Sinne von Dyson, Lieb und Simon ist damit bestätigt, und die Maschinerie ist validiert.

**2 Löcher, Zustand mit k=0:**

- Nur 50 % des Gewichts liegt bei N_L = N_R, d. h. ein Loch pro Hälfte. Im ganzen Grundzustandsraum liegt dieser Anteil zwischen 38 % und 75 %, nirgends bei 100 %.
  - Weil Θ die Teilchenzahl erhält, ist das strukturell unvereinbar mit M ≥ 0.
  - Das gilt für jede spiegelartige Zerlegung in zwei gleich große Hälften mit teilchenzahlerhaltendem Θ.
  - Ein Θ mit Teilchen-Loch-Transformation scheidet aus, weil der t-J-Platzraum {0,↑,↓} keine Teilchen-Loch-Symmetrie hat.
- Selbst im Block N_L = N_R = 7 ist M indefinit: negative Spektralgewichtung 16 %, mit dem günstigsten Vorzeichen pro Block. Der Block ist exakt symmetrisch.
- Fazit: Der Kandidat scheitert doppelt, durch Ladungsfluktuationen über die Spiegelachse und durch echte Indefinitheit.
- Das Muster entspricht dem repulsiven Hubbard-Modell: bei halber Füllung positiv, dotiert nicht.

## 6. Ausblick: T_c des repulsiven Modells über ρ_s(0) (Literaturlage 2026-11-21, nur Abstracts und Teile der Texte gelesen)

Idee: T_c ≈ c · ρ_s(0). Den Faktor c eicht man am attraktiven Modell. Vorläufig ist c = T_KT/ρ_s(0) ≈ 0,9 ± 0,1 bei U = −4, n = 0,5 (ρ_s(0) ≈ 0,13–0,14, Schranke ⟨−k_x⟩/4 = 0,143). Für die d-Welle kommt eine Knotenkorrektur dazu, geschätzt c ≈ 0,5–0,9.

Gesucht ist ρ_s(0) des repulsiven Modells bei U = 8, t′ ≈ −0,2, δ = 1/8. Eine kontrollierte Rechnung dafür habe ich nicht gefunden.

- t′ = 0, U = 8, δ = 1/8: Konsens aus DMRG, AFQMC, DMET und iPEPS ist ein Streifenzustand ohne SC (Qin et al., PRX 10, 031016 (2020)). Dort ist also ρ_s(0) = 0.
- Rende, Viteritti, Georges, arXiv:2608.12465 (NQS, t′ = −0,2): d-Welle, Δ_SC = 0,022(1). Eine Steifigkeit geben sie nicht an.
- Paramekanti, Randeria, Trivedi, PRB 70, 054504 (projizierte d-Welle, t′ = −t/4, J = t/3): D_low ≈ 90 meV ≈ 0,3 t bei x ≈ 0,2, D_low ∝ x.
  - Die Normierung (2/π)∫σ entspricht laut f-Summenregel ⟨−k_x⟩; die Summary des Abschnitts X habe ich nicht wörtlich gelesen.
  - Daraus folgt ρ_s = D_s/4 ≤ D_low/4 ≈ 0,075 t bei x = 0,2, also ≲ 0,05 t bei x = 1/8. Das ist eine variationelle obere Abschätzung.
- arXiv:2604.01737 (Wang & Lin, „sign-free … stiffness dome“): ρ_s ≈ 0,38 t bei δ = 1–7 %.
  - Gerechnet als Mean-Field-Steifigkeit auf einem „dressed band“, ohne Vertexkorrekturen.
  - Die Normierung ist nicht mit unserer abgeglichen.
  - Der Wert ist um ein Vielfaches größer als unsere voll gepaarte ρ_s(0) beim attraktiven Modell. Ich halte ihn für nicht verwendbar.
- Grobe Abschätzung mit Paramekanti: T_c ≈ (0,5–0,9) × (0,03–0,05) t ≈ 0,015–0,045 t, mit t = 0,3 eV also etwa 50–150 K. Experiment bei x = 1/8: 30–60 K.
- Eine kontrollierte ρ_s(0) für den Fall t′ ≠ 0, zum Beispiel per NQS mit Twist auf 8×8, wäre eine echte Lücke in der Literatur.

**t′ aus ab-initio-Rechnungen** (2026-11-21, nur Abstracts und Suchergebnisse gelesen):

- Pavarini et al., PRL 87, 047003 (2001), LDA: |t′/t| ≈ 0,1 (La₂CuO₄), ≈ 0,3 (YBCO, Bi2212). Je größer die Reichweite des Hüpfens, desto höher ist T_c,max.
  - Einwände: Kent et al. 2008; Mishonov et al. 2004.
- Hirayama, Yamaji, Misawa, Imada, PRB 2018 (arXiv:1708.07498), MACE/cGW, Einband:
  - Hg1201: t = 0,509, t′ = −0,127, t″ = 0,077 eV, also t′/t ≈ −0,25 und t″/t ≈ 0,15; U = 4,37 eV, also U/t ≈ 8,6. [14.12.: Mischung – U = 4,37 eV stammt aus Hirayama 2018 (dort t = 0,453–0,461, U/t ≈ 9,5); das MACE-Modell zu t = 0,509 hat U = 3,85 eV, U/t = 7,56, plus V_1 = 0,83 eV.]
  - La₂CuO₄: t′/t ≈ −0,15, U ≈ 5,0 eV.
- Morée et al. (arXiv:2206.01510): Bi2201, Bi2212, Hg1201, CaCuO₂. Die Werte habe ich nicht gelesen.
- Test für den T_c-Weg: ρ_s(0) gegen t′ (0 … −0,3) bei U/t ≈ 8–10.
  - Gibt c · ρ_s(0) das Verhältnis der Materialien wieder? T_c,max ist etwa 38 K für LSCO und 97 K für Hg1201.
