# Xu-Punkt mit VAFQMC: Ergebnisse 20./21.12.2026

$U=8$, $t'=-0.2$, $t''=0$, Lochdotierung 1/8. Referenz: Xu et al., Science 2024, $\Delta_d=0.017(3)$ im thermodynamischen Limes
(Plateau $4\Delta_d^2\approx0.0012$), Supraleitung zusammen mit teilgefüllten Streifen. Methode: [tutorial_vafqmc.md](tutorial_vafqmc.md);
Größen und Fallstricke: [tutorial_schaleneffekt.md](tutorial_schaleneffekt.md). Alle Werte variationell (obere Schranken der Energie).

**Produktionsstand:** Alle VAFQMC-Rechnungen bis 21.12.2026 (Roth geschlossene Schale, Xu-Punkt 12×12/16×8, Streifen, transversaler Test) liefen mit dem Code von Commit `490668c` (Archiv-Historie, s. `betrieb.md`; Git-Tag `vafqmc-produktion-2026-12`; Code in `code/` identisch mit `275b45d`). Danach nur Kommentare/Hilfetexte (`b9bd64e`, `4a69186`) und eine Abbruchmeldung für `--nambu --apbcy`; Rechenweg unverändert.

## 1. Energien und Paarkorrelation

| Zustand | 12×12 $E/N$ | $P_d^\mathrm{vert}$-Plateau | 16×8 $E/N$ | $P_d^\mathrm{vert}$-Plateau |
|---|---|---|---|---|
| homogen normal (Mittel 10 Twists) | −0.7359 | 0.00005 | −0.7343 | 0.00013 |
| homogen BCS, projiziert (Mittel 10 Twists) | **−0.7425** | **0.00307(6)** | −0.7368 | 0.00118(12) |
| Streifen ohne Paarung | −0.7405 (Twist (0, 0.13)) | ~0.0006 | **−0.7469** (APBC-y, halbgefüllt) | ~0.0001 |
| Streifen plus Paarung | −0.7416 (Twist (0, 0.13)) | **~0.0013** | −0.7467 | ~0.0002 |

- 12×12: Paarung senkt die Energie gegenüber homogen normal an allen 10 Twists, $\Delta E/N=-0.0066(8)$. Streifen plus Paarung liegt
  innerhalb ~0.001 gleichauf; sein Plateau entspricht $\Delta_d\approx0.018$ (Xu: 0.017(3)), aus einem Twist.
- 16×8: Der halbgefüllte Streifen ohne Paarung ist Grundzustand (0.010 unter homogen BCS); Paarung darauf bringt nichts.
- Kanonischer Normalzustand 12×12 PBC $E/N=-0.734465(80)$ gegen Rendes Pfaffian-NQS $-0.74425$: VAFQMC (4 Schichten, $\tau=0.5$)
  liegt 1.3 % höher.

## 2. Steifigkeiten

Lokal ($d\langle J\rangle/dA$ am festen Zustand, Drude-artig, obere Schranke für $D_s$); x quer, y entlang der Streifen:

| Zustand | 12×12 $\rho_x$ / $\rho_y$ | 16×8 $\rho_x$ / $\rho_y$ |
|---|---|---|
| homogen normal (Basispunkt wie Streifen) | 0.072 / 0.072 | 0.070 / 0.069 |
| homogen normal (Mittel 4 Twists) | 0.067 / 0.067 | 0.069 / 0.072 |
| homogen BCS (Mittel 10 Twists) | 0.061 / 0.060 | 0.065 / 0.063 |
| Streifen ohne Paarung | 0.013 / 0.021 | −0.003 / 0.026 |
| Streifen plus Paarung | 0.018 / 0.024 | 0.001 / 0.030 |

Transversal ($\rho_T$ bei $q=2\pi/12$, 12×12, Mittel über 10 Twists; superfluider Anteil, Meißner-Antwort):

| Zustand | $\rho_{T,x}$ | $\rho_{T,y}$ |
|---|---|---|
| homogen BCS | **+0.0153(20)** | **+0.0139(23)** |
| homogen normal | −0.0033(9) | −0.0031(7) |
| freies Gas | −0.006 | −0.003 |

- Gepaart: an 10 von 10 Twists positiv, im Mittel +0.0146(18). Ungepaart: wie das freie Gas (metallisch). Damit ist auf 12×12
  superfluides Gewicht sichtbar, das an der Paarung hängt: etwa 25 % der lokalen Steifigkeit, teils wegen der Dämpfung bei
  $q=2\pi/12$ ($\xi > L/2\pi$).
- Streifen drücken die lokale Steifigkeit auf 0–0.03; Paarung auf dem Streifen hebt sie um 0.003–0.006 an.

Transversal auf den Streifenzuständen (22.12., je **ein** Twist, $q=2\pi/L_\perp$; x quer, y entlang der Streifen):

| Zustand | 12×12 $\rho_{T,x}$ | 12×12 $\rho_{T,y}$ | 16×8 $\rho_{T,x}$ | 16×8 $\rho_{T,y}$ |
|---|---|---|---|---|
| Streifen plus Paarung | −0.0011(5) | +0.0046(8) | +0.0006(7) | +0.0292(7) |
| Streifen ohne Paarung | −0.0039(7) | +0.0057(5) | −0.0011(3) | +0.0272(5) |
| Unterschied | +0.0028(9) | −0.0011(9) | +0.0017(8) | +0.0020(9) |

- **Kein klarer Meißner-Anteil auf den Streifen:** Die Paarung ändert $\rho_T$ um höchstens ~0.003 (homogen: +0.018). Quer zu den
  Streifen ist $\rho_T$ auch mit Paarung mit null verträglich oder leicht negativ.
- **Entlang der Streifen ist $\rho_T$ schon ohne Paarung positiv** (16×8: 0.027, gleich der lokalen Steifigkeit). Ein positives $\rho_T$
  allein belegt dort also keine Supraleitung; aussagekräftig ist nur der Unterschied zum ungepaarten Zustand. Naheliegende Deutung
  (nicht geprüft): Die Streifen leiten wie schwach gekoppelte Ketten, und eine Modulation quer zu ihnen wirkt auf jede Kette wie ein
  gleichförmiges Feld.
- Vorbehalte: je ein Twist (homogen streute $\rho_T$ zwischen den Twists um ~0.007), ein $q$, und bei der kleineren Paarung des
  Streifens ($\Delta_0=0.024$ gegen 0.059 homogen, 12×12) ist die $q$-Dämpfung vermutlich stärker. Ein kleiner superfluider Anteil ist
  damit nicht ausgeschlossen.

## 3. Einordnung für die $T_c$-Kette: welche Mechanismen führen zu einem vernünftigen $T_c$?

Ziel ist hier keine Vorhersage für Hg1201, sondern zu zeigen, welche Mechanismen in der Nähe seiner Parameter die Steifigkeit in den
passenden Bereich bringen. Direkter Maßstab ist die gemessene Steifigkeit von Hg1201 (aus der Eindringtiefe): $J\approx0.036\,t$ nahe 1/8 (74 K) und
$0.046\,t$ optimal (97 K), also $T_c/J\approx0.39$.

Zur Orientierung $T_c=c_d\,\rho\,t$ mit $t=5350$ K. Der Faktor $c_d$ für **d-Wellen-Paarung** ist keine Konstante: Er wächst, wenn die Lücke relativ zur
Steifigkeit größer wird ([tutorial_dwelle.md](tutorial_dwelle.md)). Hier stammt er aus unserem effektiven Modell (`code/kt_rg_qp.py`) mit der gemessenen
Lücke $\Delta_0=39$ meV. Der Wert 0.9 gilt nur für voll gegappte s-Wellen-Paarung.

| Zustand | $\rho$ (lokal, Mittel aus x und y) | $c_d$ | $T_c$ |
|---|---|---|---|
| Hg-Parameter, homogen, 16×16, $p\approx0.16$ | 0.12 | 0.28 | ~180 K |
| Xu-Punkt, homogen gepaart, 12×12 | 0.061 | 0.41 | ~130 K |
| Xu-Punkt, Streifen plus Paarung, 12×12 | 0.021 | 0.61 | ~70 K |
| Xu-Punkt, Streifen plus Paarung, 16×8 (stark anisotrop) | 0.015 | 0.67 | ~55 K |
| *Kontrolle: gemessenes $J$ nahe 1/8* | 0.036 | 0.51 | ~100 K (gemessen 74 K) |
| *Kontrolle: gemessenes $J$, optimal* | 0.046 | 0.46 | ~115 K (gemessen 97 K) |

**Lesart:** Die Kontrollzeilen zeigen, dass das effektive Modell $T_c$ um 15–35 % überschätzt. Damit gerechnet liegt der Streifen mit Paarung etwas unter dem
Experiment nahe 1/8 (74 K), der homogene gepaarte Zustand darüber. Dasselbe sagt der direkte Vergleich der Steifigkeiten: 0.021 und 0.061 rahmen
die gemessenen 0.036 ein, jeweils mit einem Faktor von etwa 1.7. Beide Zustände liegen auf 12×12 energetisch fast gleichauf. Schwächere, fluktuierende oder
nur teilweise geordnete Streifen wären ein naheliegender Weg dazwischen; gerechnet ist das nicht. Die Annahmen des effektiven Modells verschieben die Werte um etwa ±20 %
(Streifen 54–80 K, homogen 110–146 K), nicht aber ihre Reihenfolge. Unsicher ist außerdem, dass die Lücke für beide Zustände gleich angesetzt ist und das Modell keine Streifen kennt.

**Mechanismen:**

1. **Streifen senken die Steifigkeit**, auf 12×12 von 0.067 auf 0.013–0.024. Das ist der stärkste Effekt. Er kommt von der Ladungs- und
   Spinordnung, nicht von der Paarung: Ohne Paarung ist $\rho$ schon fast so klein.
2. **Antiferromagnetische Ordnung** wirkt in dieselbe Richtung: bei Hg-Parametern auf 8×6 $\rho_x$ 0.079 statt 0.120 (−35 %).
3. **Paarung** macht aus dem Drude-Gewicht eine superfluide Steifigkeit. In einem sauberen Supraleiter ist bei $T=0$ $\rho_s=D$;
   deshalb müssen sich die lokalen Werte mit und ohne Paarung nicht unterscheiden.

**Was gezeigt ist und was vorausgesetzt wird:**

- Gezeigt: Am Xu-Punkt gibt es zwei fast gleich tiefe Zustände mit Paarplateau, deren lokale Steifigkeiten das Experiment einrahmen. Die Kette
  gibt dafür ~70 K (Streifen) und ~130 K (homogen), gegen 74 K im Experiment.
- Indizien für Supraleitung, nach Stärke:
    - *Homogen gepaart, 12×12: deutlich.* Paarplateau, Energiegewinn durch Paarung an allen 10 Twists und eine transversale Antwort
      $+0.0146(18)$, positiv an 10 von 10 Twists; ungepaart ist sie negativ wie im freien Gas.
    - *Streifen plus Paarung, 12×12: schwächer.* Das Paarplateau entspricht dem Wert von Xu et al. In der transversalen Antwort ist der
      Unterschied zum ungepaarten Streifen klein: quer $+0.0028(9)$, entlang $-0.0011(9)$, aus einem Twist.
    - Beide Zustände liegen auf 12×12 energetisch innerhalb ~0.001 pro Platz gleichauf.
- **Warum 25 % sichtbar nicht heißt, dass nur 25 % superfluid sind:** $\rho_T$ ist erst für $q\to0$ gleich $\rho_s$. Ein *vollständig* superfluider
  Mean-Field-Zustand mit den trainierten Parametern ($\Delta_0=0.059$) zeigt an denselben 10 Twists bei $q=2\pi/12$ nur 22(1) % seiner lokalen
  Steifigkeit, positiv an 10 von 10 Twists; ungepaart −4 %, an keinem positiv (`code/bdg_rhoT_protocol.py`). Gemessen sind 24(3) % bzw. −5 %.
  Bei halbem $q$ wären es 43 %, bei einem Achtel 76 % (`code/bdg_rhoT_q.py`). Dieselbe Dämpfung sieht man
  im attraktiven Modell, das sicher supraleitet: DQMC bei $T=0.1$ gibt transversal nur 71 % der gleichförmigen Steifigkeit auf 8×8, 88 % auf
  16×16. Unser Ergebnis ist mit voller Superfluidität verträglich, beweist sie aber nicht:
  Ist die wirksame Lücke relativ zum Hüpfen größer als die trainierte, wäre mehr zu erwarten (46 % bei $\Delta_0=0.156$).
- **Möglicher Test ohne größere Fläche:** 24×6 hat so viele Plätze wie 12×12, aber das halbe $q$ in der langen Richtung. In Mean-Field steigt der
  sichtbare Anteil an den vier Randbedingungen ohne Paarimpuls (PBC/APBC) von 25 % auf 44 % (`code/bdg_rhoT_elongated.py`).
- Angenommen bleibt daher $\rho_s=D$. Die transversale Zahl ist als Schätzung für $\rho_s$ nur eine untere, die lokale eine obere.
- Einschränkungen: je ein Twist; auf 16×8 ist $\rho$ quer fast null, mit dem geometrischen statt dem arithmetischen Mittel bliebe dort nur etwa ein Drittel der Steifigkeit.
- Nicht übertragen auf Hg1201: Dort ist $t''=0.18$ statt 0. Bei $p\approx0.16$ lagen die gerechneten Streifen (kanonisch, 16×16) über dem
  homogenen Zustand und hatten $\rho$ 0.06–0.11. Bei 1/8 ist Hg nicht gerechnet (zurückgestellt).
- Offen: Streifen plus Paarung bei weiteren Twists; zweites $q$ bzw. größere Zelle; Größenserie mit kanonischen (vorzeichengünstigen)
  Normal- und Streifenzuständen.

Daten: `data/nqs/v3060t/run`, `data/nqs/v3090x/run`, `data/nqs/vtrans/run`, `data/nqs/box_ysb`. Protokoll: [projekt_hg1201.md](projekt_hg1201.md).
