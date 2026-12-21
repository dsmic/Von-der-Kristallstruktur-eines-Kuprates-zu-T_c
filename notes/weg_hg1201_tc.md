# Von Hg1201 zu T_c: unser Weg

Stand 9.12.2026. Dieser Text erzählt den Weg in der Reihenfolge der Kette, mit den Entscheidungen, Sackgassen und dem, was offen bleibt.
VAFQMC (Paarung, Streifen, Twists) erklärt `tutorial_vafqmc.md`. Details zur Steifigkeitsmessung stehen in `tutorial_steifigkeit_hg1201.md`, Rohdaten und Protokoll in `projekt_hg1201.md`.

---

## 1. Ziel und Kette

Wir wollen $T_c$ von HgBa$_2$CuO$_{4+\delta}$ (Hg1201, optimal dotiert $T_c\approx97$ K) aus einer Kette abschätzen, deren Glieder einzeln
prüfbar sind:

$$T_c \;=\; c\cdot\rho_s(0)\cdot t .$$

| Glied | Bedeutung | Woher |
|---|---|---|
| $t,\,t',\,t'',\,U$ | Einband-Hubbard-Modell der CuO$_2$-Ebene | DFT + Wannier (eigen), $U$ aus cGW (Literatur) |
| $\rho_s(0)$ | Phasensteifigkeit des Grundzustands, in Einheiten von $t$ | NQS (neuronaler Quantenzustand) |
| $c$ | $T_{KT}/\rho_s(0)$, wie schnell $\rho_s(T)$ mit $T$ fällt | DQMC (s-Welle), effektives Modell (d-Welle) |

Von Anfang an war klar: Das ist eine **Abschätzungskette, keine kontrollierte Rechnung**. Ziel war ein $T_c$ mit ehrlichem Fehlerband
(erwartet Faktor ~2).

## 2. Das Modell (Phase B)

- **DFT:** Quantum ESPRESSO (PBE), Struktur nach Chmaissem et al. 1993, Wannier90 für das Cu-$d_{x^2-y^2}$-Band.
- **Ergebnis:** $t=0{,}461$ eV (5350 K), $t'/t=-0{,}19$, $t''/t=+0{,}18$. $t$ stimmt mit cGW (Hirayama et al. 2018) überein,
  $t'$ liegt zwischen deren GWA (−0,16) und cGW (−0,26).
- **Nebenbefund:** Beim Vergleichsmaterial La$_2$CuO$_4$ ist das effektive $t'$ klein (−0,06), weil $d_{z^2}$ dort näher liegt und stärker koppelt
  (Sakakibara-Mechanismus, mit einem Zweibandmodell nachgeprüft). Der Materialvergleich ist danach zurückgestellt.
- **$U/t=8$:** eine Wahl, gestützt auf MACE (Hirayama/Ohgoe, $U\approx3{,}85$ eV $\approx8{,}4\,t$). **Eigenes cRPA** (RESPACK, 8×8×4 k, 150 Bänder):
  Die Nachbarwechselwirkungen sind konvergiert, $V_1\ldots V_4=1{,}34/0{,}85/0{,}66/0{,}57\,t$. $U$ konvergiert in der Abschneideenergie
  der Polarisation nicht (3→6 Ry: 8,8→6,6 $t$); extrapoliert $U\approx4{,}2$–5,2 $t$. Einfaches Einband-cRPA schirmt bekanntlich zu stark ab
  (das korrigiert MACE); ab initio ist $U$ damit nur auf 4–9 $t$ eingegrenzt und das schwächste Glied des Modells.
- **Füllung:** $n\approx0{,}86$ (Lochdotierung ~0,15, nahe optimal), auf den Clustern so gewählt, dass die freie Fermischale geschlossen ist.

## 3. Der Faktor c für s-Welle: Eichung am attraktiven Modell (Phase A)

Im attraktiven Hubbard-Modell ($U<0$) hat DQMC kein Vorzeichenproblem. Dort ist alles exakt messbar:
$\rho_s(T)$, der KT-Schnittpunkt mit $2T/\pi$ und $\rho_s(0)$.

- $U=-4$, $n=1/2$: $T_{KT}=0{,}121(6)$, $\rho_s(0)=0{,}135(5)$, also $c=0{,}90\pm0{,}05$.
- $U=-4$, $n=7/8$: $c=0{,}90\pm0{,}04$.
- Das klassische XY-Modell hat 0,893. Bei voll gegappter Paarung ist $c$ also robust.

Gleichzeitig war das attraktive Modell der **Prüfstand für den NQS** (Phase C): Steifigkeit auf 8×8 bei $n=1/2$ 0,137(6) gegen DQMC 0,135(2),
bei $n=7/8$ 0,163(5) gegen 0,157(4). Energie 8×8 $n=7/8$: $1{,}5\cdot10^{-3}$ pro Platz über AFQMC (varbench).

## 4. Der Ansatz im repulsiven Modell und seine Prüfung

**Ansatz.** Ein Paarteil $f(i-j)$ (Determinante aus Singulett-Paaren) mit Transformer-Backflow („SBP“, $d=32$, 4 Schichten, 4 Köpfe,
36 000–43 000 Parameter). Für Twists ist komplexer Backflow nötig (`--cy`). Optimiert mit MinSR, 4096 Samples pro Schritt, zum Schluss
abklingende Lernrate.

**Prüfungen gegen exakte oder beste bekannte Ergebnisse ($U=8$):**

| Test | NQS | Referenz |
|---|---|---|
| 4×4, 5+5 (geschlossene Schale), Energie | −17,498 | ED −17,510 |
| 4×4, 5+5, Steifigkeit | 0,142 | ED 0,133 |
| 4×4, 8+8 (Mott-Isolator), Steifigkeit | −0,017(4) | ED −0,019 (Schranke 0,117) |
| 8×4, $t'=0$, Energie | −24,415(4) | varbench-HFDS −24,426(2) |
| 16×4, $t'=0$, Energie | −48,519 | HFDS mit Streifenvorgabe −48,192 (variationell, also NQS besser) |

**Fallstrick 4×4 mit 7+7:** Der Grundzustand ist über $K=(0,0),(\pi,0),(0,\pi)$ entartet, die freie Schale ist offen. Dort liegt der Ansatz
0,3–0,4 daneben, auch mit Twist und auch für ungerade Teilchenzahl. 4×4-Tests nur mit 5+5.

## 5. Die Steifigkeit ρ_s(0) für Hg (Phase D)

**Messung.** Ein homogenes Vektorpotential $A$ (Peierls-Phase pro Bindung) ist ein Fluss durch den Torus. Für einen Supraleiter gilt
$E(A)-E(0)=2N\rho A^2$. Dieses $\rho$ ist genau die Steifigkeit $J$, die man experimentell aus $\lambda_{ab}$ erhält; KT-Kriterium $\rho_s(T_c)=2T_c/\pi$.

**Was dabei schiefging und was wir daraus gelernt haben:**

1. *Ohne komplexen Backflow* friert der Twist-Zustand ein (Hg 12×6: $\rho$ an der diamagnetischen Schranke). Mit `--cy` behoben.
2. *Die Schranke selbst* war zunächst falsch berechnet (nur nn-Bindungen; mit $t'$, $t''$ ist sie 0,206 statt 0,150). Korrigiert am 5.12.
3. *Energiedifferenzen getrennt trainierter Zustände* tragen Versätze von einigen 0,01. Auf 16×8 gab das $\rho_x=0{,}077$ statt 0,101.
   **Lösung: der Strom.** Nach Hellmann–Feynman ist $dE/dA=\langle\partial H/\partial A\rangle$, also $\rho=\langle J\rangle/(4NA)$ an einem
   einzigen Zustand gemessen. Bei $U=0$ exakt geprüft.
4. *Die Tangentialmethode* (lineare Antwort im Parameterraum) erfasst nur ~5 % der Relaxation. Die Twist-Zustände sind nichtlinear
   verbunden; die Methode ist verworfen.
5. *Byers–Yang* (halbe Flussperiode als Paarungsnachweis): mit dem Paaransatz falsch positiv (4×4, $U=8$: $\delta=0{,}32$ gegen ED 0,003).
   Verworfen.

**Ergebnisse (Hg, $U=8$):**

| Gitter | $\rho_x$ | $\rho_y$ | Methode |
|---|---|---|---|
| 12×6, 31+31 | 0,151(4) | – | $\Delta E$, vorwärts |
| 16×8, 54+54 | **0,101(1)** | **0,133(2)** | Strom, A-Scan 0,025–0,075 (konstant) |

![E gegen A auf 16×8: Energien (Punkte), Steigung aus dem Strom (Striche), Parabeln mit $\rho$ aus dem Strom.](../plots/EvsA_168.png){width=75%}

**Schaleneffekte und unendliches System.** Wie viele Zustände an der Fermikante besetzt sind, hängt von Gitter und Rand ab. Wir teilen
deshalb durch die Steifigkeit freier Fermionen auf demselben Gitter: $f=\rho_{\rm NQS}/\rho_0$ misst die Wirkung der Korrelationen.
$f$ liegt bei 0,41 (16×8 x), 0,45 (16×8 y), 0,49 (12×6). Mit $f\approx0{,}43$ und $\rho_0^\infty=0{,}257$:

$$\rho_s(0)\approx0{,}11\quad(\text{Spanne }0{,}105\text{–}0{,}125).$$

Zum Vergleich ergibt das Modell ohne $t'$, $t''$ im unendlichen System etwa 0,08: Der Faktor ~1,4 stammt überwiegend aus der freien Bandstruktur.

## 6. Der Faktor c für die d-Welle

Mit $c=0{,}9$ käme $T_c\approx530$ K heraus. Für die d-Welle ist $c$ kleiner, weil Knotenquasiteilchen $\rho_s(T)$ schon weit unter $T_c$ linear
abbauen. Direkt im Hubbard-Modell können wir das nicht rechnen: Auf erreichbaren Clustern ist der Niveauabstand an der Fermikante
(0,12–0,24 $t$) größer als die Lücke ($\Delta_0\approx0{,}09\,t$).

**Effektives Modell (8.–9.12.).** Wir trennen die Skalen:

- Quasiteilchen aus einem BdG-Hamiltonian mit $t_{\rm eff}=f\,t$ (so dass $\rho(0)=0{,}254\,t_{\rm eff}$ dem NQS-Wert entspricht),
  d-Welle mit $\Delta_0=39$ meV aus ARPES (Vishik et al. 2014), also $\Delta_0=0{,}20\,t_{\rm eff}$.
- Darüber die Phase des Ordnungsparameters als klassisches Feld, gewichtet mit der freien Energie der Quasiteilchen.

Zwei unabhängige Rechnungen:

| Rechnung | $T_{KT}/t_{\rm eff}$ | $c_d$ |
|---|---|---|
| KT-Renormierung mit quasiteilchen-reduziertem $\rho_b(T)$ (`code/kt_rg_qp.py`) | 0,0765 | 0,30 |
| Monte Carlo mit Blockphasen (Blockgröße ≈ $\xi_0$), fermionischer Helizitätsmodul, L = 32 und 48 (`code/dwave_block_mc.py`) | 0,0753 (beide L) | **0,30** |

Die erste Version mit Phasen auf jedem Gitterplatz war unbrauchbar: Ein einzelner Phasensprung kostet nur Kondensationsenergie, die Phase
ist sofort ungeordnet. Sie lebt erst auf der Skala der Kohärenzlänge $\xi_0\approx4a$; daher die Blöcke.

Empfindlichkeit: $\Delta_0=0{,}12/0{,}32\,t_{\rm eff}$ gibt $c_d=0{,}23/0{,}39$. Experimentelle Abschätzungen aus $\lambda(T)$ (μSR, YBCO-Werte aus
dem Gedächtnis) liegen bei 0,27–0,45.

## 6a. $\rho$ gegen das Experiment (direkter Vergleich)

Die Eindringtiefe $\lambda_{ab}$ misst bei $T\to0$ genau die Größe, die wir rechnen: $J=\hbar^2 d/(4\mu_0e^2\lambda_{ab}^2)$ pro Lage
($d=c=9{,}5$ Å), in derselben Konvention wie $\rho$ aus $E(A)$ (Abschnitt 5). Das ist der einzige Punkt der Kette, an dem eine
Zwischengröße direkt gemessen ist.

| Größe (in $t=0{,}461$ eV) | Wert | Quelle |
|---|---|---|
| $\rho$, unser Modell ($U=8$, ohne $V_n$), auf den thermodynamischen Limes skaliert | 0,11 (0,105–0,125) | NQS, Abschnitt 5 |
| $\rho$ auf 12×6: Hg ($U=8$) / Schmid ohne $V_n$ / Schmid mit $V_n$ | 0,124 / 0,111 / 0,132 | NQS, gleicher Cluster |
| $\rho$ auf 12×6, eigenes cRPA-Modell mit $V_n$: $U=8{,}8$ / 7,8 / 5,0 | 0,126 / 0,139 / 0,193 | NQS, gleicher Cluster |
| **$J$ aus $\lambda_{ab}\approx155$ nm** | **0,046 (0,041–0,051)** | μSR, NMR, auf optimal interpoliert |
| suprafluides Gewicht (Optik, 10 K) | 0,040 | van Heumen et al. 2007 |
| Drude-Gewicht des Normalzustands (Optik, 300 K) | 0,064 | van Heumen et al. 2007 |

Lesart:
- Unser $\rho$ ist 2,4× größer als $J$ und schon 1,7× größer als das Drude-Gewicht des Normalzustands. Der Fehler sitzt also nicht
  erst in der Kondensation (im Material kondensieren ~60 %), sondern schon in der Kohärenz des Einbandmodells bzw. des Ansatz-Zweigs.
- Der Faktor $c$ ist dagegen konsistent: gemessenes $T_c/J\approx0{,}39$ liegt im Band $c_d\in[0{,}3;\,0{,}5]$. Der Faktor ~1,8 in $T_c$
  (Abschnitt 7) kommt damit praktisch ganz aus $\rho$.
- Vorbehalte: $J$ hängt an der Wahl von $d$ und an der Interpolation von $\lambda$ auf optimale Dotierung; unser $\rho$ ist $D$, nicht $D_s$
  (wirkt nach oben, also in Richtung des Befunds); ein sauberes Modell ohne Unordnung und Phononen muss $J$ nicht treffen (Homes' Gesetz).

## 7. Ergebnis

| | $\rho_s(0)$ | $c$ | $T_c$ |
|---|---|---|---|
| s-Welle (voll gegappt) | 0,11 | 0,90 | 530 K |
| d-Welle, effektives Modell | 0,11 | 0,30 | **175 K** |
| Spanne ($\rho$ 0,105–0,125, $c_d$ 0,26–0,39) | | | 145–260 K |
| Experiment | $J\approx0{,}046$ (0,041–0,051) aus $\lambda_{ab}\approx155$ nm | $T_c/J\approx0{,}39$ | 97 K |

Die Kette landet einen **Faktor ~1,8 über dem Experiment**. Das ist innerhalb des eingangs erwarteten Fehlerbands.

**Nachtrag 14.12. (Gutachten, `review_struktur_tc.md`).** (a) Für $c_d$ geben wir besser ein Band an: $c_d\in[0{,}3;\,0{,}5]$ (unteres Ende unsere Kette,
oberes das effektive Modell mit gemessenem $J$; empirisch $T_c/J\approx0{,}39$). (b) Alle großen bekannten Fehlerposten (Ansatz-Zweig homogen statt
gestreift, $D$ statt $D_s$) wirken nur nach unten; 175 K ist daher eine obere Abschätzung, „$T_c$ des homogenen d-Wellen-Zweigs“. (c) Negativkontrolle:
Dieselbe Kette gibt für $t'=t''=0$ ($\rho^\infty\approx0{,}08$, Abschnitt 5), wo nach Konsens keine Supraleitung vorliegt, 130–210 K; die Kette
unterscheidet in dieser Form nicht zwischen Supraleiter und Metall. (d) Querprobe Optik (van Heumen et al. 2007, Hg1201): suprafluides Gewicht
$\approx0{,}040\,t$ (passt zu $J$), Drude-Gewicht des Normalzustands bei 300 K $\approx0{,}064\,t$ – schon das normale Drude-Gewicht ist ~1,7× kleiner
als unser $\rho\approx0{,}11$, davon kondensieren ~60 %. (e) Zweite empirische Eichung über die Paaramplitude (Schmid et al. 2023,
$T_c\approx0{,}16\,|t|\,F_{SC}$, $F_{SC}=4\Delta_b$): 127 K mit dem 12×12-Plateau ($\Delta_b=0{,}037$), ~75 K mit dem Größenabschlag des Original-SBP.

**Wo der Faktor steckt (Gegenprobe mit gemessenem $J$, 9.12.).** Setzt man in das effektive Modell statt unseres $\rho$ die gemessene
Steifigkeit $J\approx0{,}046\,t$ ein (bei gleichem $\Delta_0=39$ meV aus ARPES, also $\Delta_0/t_{\rm eff}=0{,}42$–0,52), gibt die
KT-Rechnung $c_d=0{,}44$–0,49 und

$$T_c\approx105\text{–}120\text{ K},\qquad 2\Delta_0/T_c\approx7{,}7\text{–}8{,}7\qquad(\text{gemessen }97\text{ K},\ 9{,}3).$$

Das effektive Modell mit den beiden gemessenen Eingaben trifft das Experiment also auf 10–25 %, und $c_d\approx0{,}45$ liegt nahe am
experimentellen $T_c/J\approx0{,}39$. **Der Faktor 1,8 kommt damit praktisch ganz aus $\rho$**: Unser $\rho$ ist 2,4× zu groß.
Das kleinere $c_d=0{,}30$ in unserer Kette ist eine Folge davon, denn bei zu großem $\rho$ ist $\Delta_0/t_{\rm eff}$ zu klein und die Quasiteilchen
bauen $\rho_s(T)$ relativ stärker ab. Das gleicht den Fehler in $\rho$ teilweise aus.

## 7a. Annahmen und Grenzen

**Welcher Zustand?** Wir wollen den supraleitenden Zustand verstehen und wählen deshalb einen Ansatz, der Paarung bevorzugt und keine
Ladungsstreifen ausbildet. Im reinen Hubbard-Modell bei 1/8 ist dieser Zustand nach den besten Rechnungen nicht der Grundzustand: Die Methode
mit der niedrigsten Energie (VAFQMC; Shang & Yang 2026) findet gefüllte Streifen ohne aufgelöste Supraleitung. Der Abstand beider Zustände
ist aber klein, bei gleicher Methode etwa $0{,}005\,t$ pro Platz (varbench: VMC-Streifen gegen VMC-BCS, FN-Streifen gegen FN-BCS), und
Zusatzterme wie $t'<0$ verschieben das Gleichgewicht nachweislich in Richtung Paarung (Xu et al. 2024; Shang & Yang 2026). Wir nehmen an,
dass das reale Material auf der supraleitenden Seite liegt, wie es das Experiment zeigt. Dann ist $\rho$ die Steifigkeit dieses Zustands.
Das Modell selbst beweist die Supraleitung nicht.

**Wie gut ist unser Zustand?** Direkter Vergleich auf 16×16 (periodisch, $t'=0$, $U=8$, $n=7/8$; varbench):

| Methode | $E$ pro Platz | V-Score |
|---|---|---|
| VAFQMC (Streifen) | −0,7587 | 0,001 |
| Fixed-Node, Streifen / BCS | −0,7544 / −0,7499 | – |
| **NQS, unser Ansatz** | **−0,7503** | **0,011** |
| VMC, Streifen / BCS | −0,7489 / −0,7439 | 0,010 / 0,018 |

Unser Zustand ist besser als beide VMC-Zustände und gleichauf mit Fixed-Node-BCS, liegt aber $0{,}008\,t$ pro Platz über VAFQMC. Er zeigt
inkommensurable Spinkorrelationen mit der Streifenperiode 16 wie VAFQMC, aber keine Ladungsmodulation, und ein Plateau der d-Paarkorrelation
($P_d\approx0{,}008$ bis zum größten Abstand), das VAFQMC nicht findet. Die $0{,}008\,t$ enthalten den ganzen Variationsfehler, nicht nur die
Wahl der Phase; den Abstand Streifen gegen Paarung bei gleichem Ansatz können wir selbst nicht messen. $\rho_x$ des 16×16 (Strom bei $A=0{,}05$): 0,090(2) nach 150 und 0,088(2) nach 300 Iterationen, also $\rho/D_\text{frei}=0{,}44$ ($D_\text{frei}=0{,}201$). Der Strom ist stabil, die Energiedifferenz nicht: nach 300 Iterationen liegt $E(A)$ sogar unter $E(0)$, der untwistete Zustand ist schlechter konvergiert. Zum Vergleich 16×8 bei $t'=0$: 0,41, 12×6: ≈ 0,5, Experiment 0,2–0,3.

**Weitere Annahmen:** $\rho$ aus der Twist-Krümmung ist das Drude-Gewicht $D$ (gleich $\rho_s$ nur im Supraleiter) und variationell nicht
abgesichert (Abschnitt 8.1); $U$ ist ab initio nur eingegrenzt (Abschnitt 2); Einbandmodell ohne Unordnung, Zwischenlagen und Phononen;
$c_d$ aus einem effektiven Quasiteilchenmodell (Abschnitt 6).

## 8. Was offen ist, nach Gewicht

1. **$\rho_s$ gegen das Drude-Gewicht.** Die Twist-Krümmung misst auf einem endlichen Torus das Drude-Gewicht $D$. Nur für einen Supraleiter
   gilt $D=\rho_s$. Unser $\rho$ liegt etwa 2,4× über dem experimentellen $J$ (Spanne 2,1–3,0). Die Paarkorrelation zeigt ein Plateau, aber auch dort, wo die
   Literatur keine Supraleitung findet ($t'=0$). Ein Nachweis der Supraleitung im Modell fehlt; $\rho$ ist damit streng genommen eine
   obere Schranke.
   **Variationeller Vorbehalt (15.12.):** Für die Energie gilt das Variationsprinzip, für die Krümmung $E''(A)$ nicht. Ein Ansatz, der zu
   uniform bzw. zu kohärent ist, kann $D$ systematisch überschätzen, auch bei guter Energie (Becca/Tocchio sinngemäß: das Drude-Gewicht
   sei variationell nicht zugänglich, weil es angeregte Zustände braucht; SciPost-Einreichung 1905.02658). Unser Befund passt dazu:
   $\rho/D_{\rm frei}\approx0{,}5$ bei jedem $t'$ (12×6), experimentell 0,2–0,3 (Spektralgewicht unter 0,8 eV, Comanac et al. 2008;
   Drude und suprafluides Gewicht von Hg1201). Gegenargument: Auf 4×4 trifft die Twist-Krümmung des Ansatzes das exakte $\rho$ (ED) auf 4–5 %.
   Kleine Cluster prüfen aber den Wettbewerb homogen gepaart gegen gestreift kaum; das prüfen 16×8 (Streifen-kommensurabel, $t'=0$
   gegen $t'=-0{,}2$) und ggf. 16×16 (direkter Energievergleich mit varbench).
2. **Quasiteilchen-Renormierung in $c_d$.** Das effektive Modell nimmt die Quasiteilchen mit nackter Ladung, den Stromfaktor $\alpha=1$. In
   Kupraten ist $\alpha^2$ deutlich kleiner als 1 (Lee–Wen, aus dem Gedächtnis); ebenso fehlen Pseudogap und inkohärente Anteile.
   Mit gemessenem $J$ liegt das Modell schon bei $\alpha=1$ 10–25 % über $T_c$; ein kleineres $\alpha$ würde $c_d$ und $T_c$ weiter
   heben. Für den Faktor 1,8 ist $\alpha$ also nicht die Erklärung; Richtung 3 bleibt als Test des Quasiteilchenbilds interessant.
   **Richtung 3** misst das direkt: Quasiteilchenzustände $N\pm1$ bei festem Impuls $k$ im NQS, daraus $\Delta_k$ und der Quasiteilchenstrom
   $\alpha v_F$. Stand: Ansatz bei $U=0$ auf 12×6 validiert (Fehler $<2\cdot10^{-4}$). Der Test bei $U=8$ gegen ED auf 4×4 (5+5 → 5+4, 6+5) läuft.
3. **Endliche Größe von $\rho$:** etwa ±10 % (Streuung von $f$).
4. **Modellparameter (korrigiert 14.12. nach Gutachten).** $U/t=8$ ist eine Wahl, kein gerundetes cGW: $U=4{,}37$ eV (Hirayama 2018, cGW-SIC) ergibt
   mit unserem $t=0{,}461$ eV $U/t\approx9{,}5$; die früher genannten 8,6 sind $4{,}37/0{,}509$ und mischen zwei Rechnungen. Die neueren ab initio
   Modelle (MACE, Hirayama 2019 / Ohgoe 2020: $U/t=7{,}56$; Morée 2022 / Schmid 2023: 7,35) liegen *unter* 8, enthalten aber große
   Nachbarwechselwirkungen $V_1/t\approx1{,}6$–1,8, die unserem Modell fehlen. Je nach Verfahren $t=0{,}461$–0,544 eV (±8 % in $T_c$) und
   $t''/t=0{,}08$–0,18. Die Empfindlichkeit von $\rho$ auf $t''$ und $U/t$ wird gerade auf 12×6 gemessen; $V_n$ folgt. Einbandmodell ohne Unordnung,
   Zwischenlagen und Phononen. Die Kopplung zwischen den Lagen ($\gamma\approx27$–32) hebt $T_c$ über $T_{KT}$ um einige Prozent, höchstens ~10 %.

## 9. Was die Rechnung trotzdem hergibt

- Die Steifigkeit des Modells ist mit NQS auf 16×8 zugänglich und über die Strommessung robust gegen Trainingsschwankungen.
- Die Zerlegung $\rho=f\cdot\rho_0$ trennt die triviale Bandstruktur ($\rho_0$) von der Korrelation ($f\approx0{,}43$).
- Der Faktor $c$ ist für s-Welle exakt bekannt (0,9), für d-Welle über ein effektives Modell mit gemessenem $\Delta_0$ zugänglich (0,3).
  Knotenfreie Paarung würde $T_c$ bei gleicher Steifigkeit verdreifachen.
- Für einen Materialvergleich (z. B. andere $t'$) kürzt sich $c_d$ weitgehend heraus, solange die Lücke ähnlich ist.

## Anhang: Was wir gegen was geprüft haben

**Gegen exakte Diagonalisierung (alle 4×4, eigene ED):**

| System | Größe | NQS | ED | Urteil |
|---|---|---|---|---|
| $U=-4$, 4+4 | $E$ / $\rho$ | −26,9180 / 0,134(3) | −26,91954 / 0,1326 | bestanden ($6\cdot10^{-5}$, 1 %) |
| $U=-4$, 7+7 (kleines Modell) | $E$ / $\rho$ | −41,4669 / 0,160 | −41,4763 / 0,146 | $\rho$ +10 %, Twists schlechter konvergiert |
| $U=8$, 5+5 | $E$ / $\rho$ | −17,498 / 0,142 | −17,510 / 0,133 | bestanden (+5–7 %) |
| $U=8$, 8+8 (Mott) | $\rho$ | −0,017(4) | −0,019 | bestanden (Relaxation > 100 % der Schranke) |
| $U=8$, 7+7 | $E$ | 2,9 % daneben | entartet | ungeeignet als Test |
| Byers–Yang 5+5, $\theta=\pi$ | $E$ im Sektor | $U=-4$: 0,002 daneben; $U=8$: 0,16–0,48 | | $U=-4$ bestanden, $U=8$ falsch positiv |
| Phasen-Features / CNN (lineare Antwort) | Relaxation | 20–25 % / 44 % | 100 % | Methode verworfen |
| Quasiteilchen 5+4, 6+5 | $E(N\pm1)-E(N)$ | läuft | läuft | offen |

Ohne ED, aber exakt: Stromoperator bei $U=0$ (4×4, 3,09705), Quasiteilchenansatz bei $U=0$ auf 12×6 ($<2\cdot10^{-4}$).

**Gegen andere Methoden und Literatur:**

| Prüfung | Unser Wert | Referenz | Urteil |
|---|---|---|---|
| Energie 8×8, $U=-4$, $n=7/8$ | −166,395 | AFQMC −166,479(5) (varbench) | $1{,}3\cdot10^{-3}$ pro Platz |
| Energie 8×4, $U=8$, $t'=0$ | −24,415(4) | HFDS −24,426(2) (varbench) | 0,011 daneben |
| Energie 16×4, $U=8$, $t'=0$ | −48,519 | HFDS mit Streifenvorgabe −48,192 | NQS tiefer (variationell besser) |
| $\rho_s$ 8×4 / 8×8, $U=-4$, $n=1/2$ und $7/8$ | 0,137 / 0,163 | eigene DQMC 0,135 / 0,157 | +1 % / +4 % |
| $c$ (s-Welle) | 0,90 (DQMC) | klassisches XY 0,893 | stimmt |
| Eigene DMRG 16×4 | −48,0327 ($\chi=6000$) | varbench-DMRG −48,053 ($\chi=10^4$) | DMRG-Code bestätigt |
| DMRG 32×4, $t'=-0{,}25$ (Chung et al. 2020) | $K_{SC}\approx3{,}9$ | 1,62(5) auf 48×4 | nicht reproduziert ($P_{yy}$ in $\chi$ nicht konvergiert) |
| DFT $t$, $t'/t$ | 0,461 eV, −0,19 | cGW 0,461 eV, −0,26; GWA −0,16 (Hirayama) | $t$ gleich, $t'$ dazwischen |
| Streifen bei $t'=0$ (Xu et al. 2024) | DMRG 32×4: gefüllte Streifen; NQS-Torus: keine Streifen, Paarplateau | Streifen, keine SC | Widerspruch beim NQS, offen |
| $\rho$ gegen Experiment | 0,11 | $J\approx0{,}046$ aus $\lambda_{ab}\approx155$ nm (μSR, NMR; interpoliert auf optimal) | 2,4× zu hoch |
| $2\Delta_0/T_c$ | 5,2 | 9,3 (ARPES) | Modell-$T_c$ zu hoch |
| $T_c$ | 175 K | 97 K | Faktor 1,8 |

## Quellen (Auswahl)

- M. Hirayama et al., PRB 98, 134501 (2018) – ab initio Parameter.
- M. Xu et al., Science 384 (2024), arXiv:2303.08376 – Streifen und Supraleitung im Hubbard-Modell.
- I. M. Vishik et al., PRB 89, 195141 (2014) – ARPES-Lücke Hg1201.
- D. Wu et al., Science 386, 296 (2024), „Variational benchmarks for quantum many-body problems“ (varbench) – Referenzenergien 16×16.
- S. Sorella, arXiv:2101.07045 – VAFQMC, Phasendiagramm bei $U=8$.
- H. Shang, J. Yang, arXiv:2611.16430 (2026) – Multi-Referenz-VAFQMC: Streifen bei $t'=0$ und $-0{,}2$, keine aufgelöste ODLRO.
- Zhong, Li, Han, PRB 84, 024522 (2011); Mayr, Alvarez, Şen, Dagotto, PRL 94, 217001 (2005); Eckl, Scalapino, Arrigoni, Hanke, PRB 66, 140510 (2002) –
  Phasen-Quasiteilchen-Modelle.
- P. A. Lee, X.-G. Wen, PRL 78, 4111 (1997) – aus dem Gedächtnis.

Code: `code/nqs_sbp.py` (Steifigkeit, Strom), `code/nqs_sbp_qp.py` (Quasiteilchen), `code/kt_rg_qp.py`, `code/dwave_block_mc.py`, `code/ed_lanczos.py`.
Daten: `data/nqs/rh168/ascan/final/`, `data/dwmc/`, `data/ed/ed_lanczos.jsonl`.
