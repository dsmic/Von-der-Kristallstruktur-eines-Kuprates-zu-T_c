# Offene Fragen

Stand 9.12.2026, Fragen 1–3 um VAFQMC ergänzt 21.12.2026. Pro Frage: worum es geht, was wir schon wissen oder getestet haben, was sie entscheiden würde. Ungefähr nach Gewicht
für das Ergebnis $T_c$ sortiert. Erledigte Fragen nach unten in „Geklärt“ verschieben, nicht löschen.

## 1. Ist der Modellgrundzustand supraleitend ($D=\rho_s$)?

- **Worum:** Die Twist-Krümmung misst das Drude-Gewicht $D$. Nur im Supraleiter ist $D=\rho_s$. Sonst ist unser $\rho$ eine obere Schranke.
- **Bisher:**
  - Paarkorrelation $P_d$: Plateau ≈ 0,004 auf 16×8 Hg. Aber auch $t'=0$ auf 12×6 hat ein Plateau (≈ 0,005), obwohl dort laut Xu et al.
    keine Supraleitung ist. Verdacht: Der Paarteil des Ansatzes begünstigt Paarung.
  - Byers–Yang: mit unserem Ansatz falsch positiv (4×4 $U=8$), verworfen.
  - Transversale Antwort (`--mod T`): mit translationsinvariantem Ansatz unmöglich (gibt nur die diamagnetische Schranke).
- **Entscheidend wäre:**
  - Paar-Dichtematrix (ODLRO): größter Eigenwert gegen Systemgröße (12×6 → 16×8).
  - Gegenprobe mit einem Ansatz ohne Paarteil (Slater-Backflow): Bleibt das Plateau, ist es physikalisch.
  - Paarbindungsenergie $E(N+2)+E(N)-2E(N+1)$, mit dem Quasiteilchenansatz jetzt erreichbar.

- **Stand 21.12. (VAFQMC, `ergebnisse_xu_punkt.md`):**
  - Hg-Parameter: ρ ≈ 0,12 (16×16) ist ein Drude-Gewicht; starke BCS-Paarung wird variationell nicht bevorzugt, schwache ist nicht entschieden (12×6, `vafqmc_bcs_12x6.md`).
  - Roth-Modell: Das „SC“-Signal ist ein Schaleneffekt; auf der geschlossenen Schale kein Paarungsgewinn.
  - Xu-Punkt 12×12 (10 Twists): gepaart 0,0026(7) tiefer als der tiefste gefundene ungepaarte Zustand (0,0041(6) gegen den gleich lang trainierten; die früheren 0,0066 waren nicht fair verglichen), $P_d^\mathrm{vert}$-Plateau 0,00307(6). Die lokale Steifigkeit ist
    gepaart und ungepaart gleich (≈ 0,06), trennt also nicht. **Die transversale Antwort trennt:** gepaart $\rho_T=+0{,}015(2)$,
    ungepaart $-0{,}003(1)$ (freies Gas $-0{,}006/-0{,}003$) → erstes Meißner-artiges Signal.
  - Der alte Einwand „transversal unmöglich“ (oben) gilt nur für den NQS-Ansatz; VAFQMC misst $\rho_T(q=2\pi/L)$ direkt.
- **Streifen + Paarung (22.12., je ein Twist):** Paarung ändert $\rho_T$ um höchstens ~0,003 (homogen +0,018) → kein klarer Meißner-Anteil;
  entlang der Streifen ist $\rho_T$ schon ohne Paarung positiv (16×8: 0,027).
- **Nächste Schritte (nicht eingereiht):** Streifen + Paarung bei weiteren Twists; zweites $q$ bzw. größere Zelle (Extrapolation
  $q\to0$); größere Cluster mit vorzeichenfreundlichen kanonischen Normal- und Streifenzuständen als Referenz; danach Hg-Parameter.

## 2. Widerspruch zu Xu et al. bei $t'=0$

- **Worum:** Literatur (AFQMC/DMRG): Streifen, keine Supraleitung. Unsere DMRG 32×4 sieht gefüllte Streifen, der NQS-Torus 12×6 dagegen
  keine Streifen und ein Paarplateau.
- **Offen:** Findet der NQS die Streifen nicht (lokales Minimum), oder unterdrückt der Torus 12×6 sie (Periode passt nicht)?
- **Test:** Training mit Streifenvorgabe auf einem passenden Torus, Energievergleich mit dem homogenen Zustand.

- **Stand 21.12. (VAFQMC, Xu-Punkt $t'=-0{,}2$):** Streifen sind auf 16×8 der beste Zustand (halb gefüllt, E/N −0,7471, 0,016 unter
  homogen); auf 12×12 (Twist (0, 0,13)) liegen Streifen + Paarung am tiefsten, Plateau ≈ 0,0013 ≈ Xus $4\Delta_d^2$ ($\Delta_d\approx0{,}018$
  gegen 0,017(3)). Auf 16×8 bringt Paarung im Streifen nichts (Plateau ≈ 0,0002).
  Kontrolle vom 24.12.: Auch auf 12×12 ist kein Energiegewinn durch Paarung im Streifen nachweisbar, −0,0002(4) (gepaarte Parameter, Paarung entfernt).
- **Steifigkeit gegen exakt (24.12.):** auf 4×4, Dotierung 1/8, im Mittel 30–60 % zu hoch bei τ ≤ 0,5 (`tutorial_steifigkeit.md`, Abschnitt 11). Offen: Fehler auf großen Gittern; Test: freie Parameter für die Reaktion auf das Feld.
- **Bei $t'=0$ selbst (VAFQMC 16×16 PBC, 17.12.):** Der Ansatz lernt Streifen (Spinperiode 16, Ladungsperiode 8) mit E/N −0,75803(9)
  (Sorella −0,75865) → VAFQMC findet die Streifen; spricht dafür, dass der 12×6-Torus bzw. der NQS-Ansatz sie unterdrückte.

## 3. Unser $\rho\approx0{,}12$ (Hg-Parameter) liegt etwa 2,9× über dem experimentellen $J\approx0{,}042$

- **Kandidaten:** Frage 1 ($D\neq\rho_s$); Einbandmodell ohne Unordnung, Zwischenlagen, Phononen; $U/t$.
- **$\lambda_{ab}$ nachgelesen (9.12.):** μSR an nicht ausgerichteten Pulvern 194 nm ($\delta=0{,}10$, $p\approx0{,}075$) und 148 nm
  ($\delta=0{,}37$, $p\approx0{,}22$) (Panagopoulos et al., cond-mat/9903117); $^{17}$O-NMR 176(6) nm bei $T_c=74$ K, unterdotiert
  (Mounce et al., arXiv:1304.6415). **Optimal (26.12., ersetzt die Interpolation 155 nm):**
  162 nm (Suszeptibilität, Panagopoulos et al., cond-mat/0304043, Abb. 2a abgelesen), 166(7) nm (Optik, $\omega_{ps}=9600$ cm$^{-1}$, van Heumen et al. 2007), 162 nm (Magnetisierung, Villard et al. 1999, zitiert nach arXiv:1909.01618);
  Ausreißer: µSR an Pulver etwa 136 nm (Nachumi et al. 1997, aus einer Abbildung erschlossen). Also $J=\hbar^2d/(4\mu_0e^2\lambda^2)\approx225$ K $=0{,}042\,t$ (0,038–0,046), $d=0{,}951$ nm, $T_c/J\approx0{,}43$.
  Verlauf (cond-mat/0304043): 0,032 / 0,038 / 0,042 / 0,051 / 0,049 / 0,048 $t$ bei $p$ = 0,09 / 0,15 / 0,16 / 0,185 / 0,20 / 0,23.

## 4. Quasiteilchen-Renormierung $\alpha$ und $\Delta_k$ (Richtung 3)

- **Worum:** Das effektive Modell nimmt den Quasiteilchenstrom ungedämpft ($\alpha=1$). Kleineres $\alpha$ hebt $c_d$.
- **Stand:**
  - Ansatz für $N\pm1$ bei festem Impuls (`code/nqs_sbp_qp.py`): bei $U=0$ exakt.
  - 4×4 7+6 ungeeignet (entartet).
  - Test 5+4 und 6+5 gegen ED läuft (`runqp6.sh`).
- **Danach:** 12×6 Hg $U=8$, $N\pm1$ an 3–4 Punkten der Fermifläche, Energie und Strom.
- **Risiko:** Trainingsversätze (0,01–0,03) gegen $\Delta\approx0{,}09$.

## 5. $c_d$ jenseits des effektiven Modells

- **Stand:** $c_d=0{,}30$ (KT-Renormierung und Block-MC übereinstimmend).
- **Hinweis, dass etwas fehlt:** $2\Delta_0/T_c$ = 5,2 im Modell gegen 9,3 gemessen. Pseudogap und inkohärente Anteile sind nicht enthalten.
- **Neu (9.12.):** Mit gemessenem $J$ statt unseres $\rho$ gibt das Modell $c_d$ 0,44–0,49, $T_c$ 105–120 K, $2\Delta_0/T_c$ 7,7–8,7
  (gemessen 97 K, 9,3). Der Faktor 1,8 liegt also in $\rho$ (Frage 3), nicht in $c_d$. Rest: 10–25 % zu hohes $T_c$.
- **Offen:** Welcher Mechanismus senkt $T_c$ um die restlichen 10–25 %? Mögliche Kandidaten: $\alpha$ (Frage 4; senkt aber nicht),
  Amplitudenfluktuationen, Fluktuationen auf Skalen unter $\xi_0$.

## 6. Endliche Größe von $\rho$

- **Stand:** Reduktionsfaktor $f$ = 0,41 / 0,45 / 0,49 (16×8 x / 16×8 y / 12×6), daraus $\rho^\infty$ 0,105–0,125.
- **Offen:** Ein drittes Gitter mit geschlossener Schale (z. B. 24×8 APBC, 80+80) würde zeigen, ob $f$ konvergiert.

## 7. Modellparameter

- $U/t=8$ ist eine Wahl, gestützt auf Literaturwerte (7,4–9,5). Eigenes cRPA (16.12.): $V_n$ konvergiert, $U$ nicht (3→6 Ry: 8,8→6,6 $t$, extrapoliert 4,2–5,2 $t$).
  $\rho$ auf 12×6 (NQS): $U$ = 6 / 8 / 10 gibt 0,156 / 0,124 / 0,102, also etwa −11 % pro $t$; die Nachbarterme $V_n$ heben $\rho$ um 9–19 %.
- $t'$ ist verfahrensabhängig (−0,16 bis −0,26).
- Materialvergleich mit La$_2$CuO$_4$ zurückgestellt (Einbandmodell dort fraglich, Zweibandmodell nötig).

## 8. Reproduzierbarkeit des Trainings

- **Stand:** Die Energie verschiedener Läufe streut um einige 0,01. $\rho$ aus dem Strom ist davon kaum berührt.
- **Teilweise beantwortet:** Die drei x-Twists des A-Scans sind getrennt trainierte Fortsetzungen und geben $\rho$ auf 1 % gleich
  (0,1017/0,1011/0,1009). Das Rauschen der Fortsetzung ist damit klein.
- **Offen:** ein unabhängiger Grundzustand bei A=0 (anderes lokales Minimum?). Nicht billig: etwa 1000 Iterationen plus Fortsetzungen,
  rund 16–18 h auf einer 5090, auf der Box Tage. Nur machen, wenn ohnehin eine 5090 läuft.

## 9. Kleinere offene Punkte

- **Chung-DMRG** (32×4, $t'=-0{,}25$): $K_{SC}$ 3,9 gegen 1,62, nicht reproduziert. $P_{yy}$ ist in $\chi$ nicht konvergiert. Nur für die
  DMRG-Validierung relevant.
- **Byers–Yang falsch positiv bei $U=8$:** Ursache nicht abschließend geklärt (strukturelles Argument für den Paarteil vorhanden).
- **4×4 7+7:** Liegt es nur an der Entartung? Auch mit Twist A=0,3 (Lücke 0,175) 0,5–0,75 daneben, allerdings mit kleinem, unkonvergiertem
  Netz.
- **Kopplung zwischen den Lagen:** hebt $T_c$ über $T_{KT}$, für Hg1201 auf höchstens etwa 10 % abgeschätzt (`review_struktur_tc.md`).

- **Streifen mit V_n (später, bei Bedarf; Nutzer 14.12.: vorerst unwichtig):** Unterdrückt V_n Streifenkorrelationen? Translationsinvariante Zustände zeigen Streifen in N(q), S(q); aussagekräftig nur auf einem Cluster mit passender Periode (16×8: Spinperiode 8/16), nicht auf 10×10/14×14. S(q), N(q) mit und ohne V_n auf 16×8.

## Geklärt

- **16×8 $\rho_x$ = 0,077 oder 0,10?** 0,101 (Strom). Die 0,077 waren ein Trainingsversatz (8.12.).
- **Niveaukreuzung auf 16×8 im Twist?** Nein, der Zustand folgt dem adiabatischen Zweig (8.12.).
- **Ist die Anisotropie $\rho_x\neq\rho_y$ ein Streifenzeichen?** Nein, ein Schaleneffekt (7.12.).
- **Friert der Hg-Twist ein (an der Schranke)?** Nein, die Schranke war falsch berechnet (5.12.).
- **Taugt die Tangentialmethode?** Nein, sie erfasst ~5 % der Relaxation (7.12.).
- **$c_d$ aus dem effektiven Modell:** 0,30 (9.12.).
