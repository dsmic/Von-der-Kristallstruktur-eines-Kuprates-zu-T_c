# Xu-Punkt mit VAFQMC: Ergebnisse 20.–24.12.2026

**Worum es geht.** Xu et al. (Science 2024) fanden im Hubbard-Modell einen Punkt, an dem Supraleitung und Streifen zusammen auftreten: $U=8$, $t'=-0.2$, $t''=0$, ein fehlendes Elektron auf acht Plätze. Wir haben ihn nachgerechnet, weil er nahe an
Hg1201 liegt. Unsere Frage: Wie steif sind die Zustände dort, und passt das zum Experiment?

**Die Antwort kurz.** Auf 12×12 liegen zwei gepaarte Zustände fast gleich tief: ein gleichmäßiger und einer mit Streifen. Der gleichmäßige ist etwa 1.7-mal zu steif, der gestreifte etwa 1.7-mal zu weich. Welcher in Wirklichkeit gewinnt, können wir
nicht entscheiden.

Begriffe erklärt [grundbegriffe.md](grundbegriffe.md), die Methode [tutorial_vafqmc.md](tutorial_vafqmc.md), Fallstricke kleiner Gitter [tutorial_schaleneffekt.md](tutorial_schaleneffekt.md). Alle Energien sind variationell, also obere Schranken.

---

## 1. Energien und Paarkorrelation

### So sieht ein Streifen aus

![Löcher und Spins im Streifenzustand auf 12×12 und 16×8](fig/xu_streifen.png)

*Oben: Mittelwerte an jedem Platz. Je größer und dunkler der Kreis, desto mehr Löcher (0.09 bis 0.16 pro Platz). Pfeil: Spin, seine Länge ist die Stärke der Ordnung. Darunter die Mittel jeder Spalte; bei der Spinordnung ist das Schachbrettmuster herausgerechnet. Gezeigt sind die ungepaarten Zustände, aus denen die gestreiften der Tabelle entstanden sind.*

Die Löcher verteilen sich nicht gleichmäßig. Sie sammeln sich in senkrechten Linien, den **Streifen**. Dazwischen ordnen sich die Spins abwechselnd wie im undotierten Material, und an jeder Linie kehrt sich das Muster um: Dort geht die Spinordnung durch null. So stören
Löcher, die sich entlang der Linie bewegen, das Spinmuster nicht. Der Unterschied ist kleiner, als das Wort „Streifen“ vermuten lässt: Die Löcherdichte schwankt um etwa 30 % um ihren Mittelwert.

**Gefüllt oder halb gefüllt** sagt, wie viele Löcher ein Streifen pro Platz seiner Länge trägt. Auf 12×12 sind es 0.75 (zwei Streifen, 18 Löcher), auf 16×8 genau 0.5 (vier Streifen, 16 Löcher). Die Streifen müssen in das Gitter passen; deshalb gewinnt auf jedem Gitter ein anderer.

### Das Paarplateau

![Paarkorrelation gegen den Abstand auf 12×12](fig/xu_paarplateau.png){width=72%}

*Paarkorrelation $P_d^\mathrm{vert}$ auf 12×12: Weiß ein Paar an einem Ort von einem Paar in einigem Abstand? Homogen: Mittel über 10 Twists. Streifen: ein Twist. Graues Band: was die Paarung von Xu et al. ergäbe ($4\Delta_d^2$ mit $\Delta_d=0.017(3)$, auf unendliche Größe hochgerechnet).*

In einem Supraleiter fällt diese Größe mit dem Abstand nicht auf null, sondern bleibt auf einem festen Wert stehen. Genau das sieht man: Ab Abstand 3 sind alle Kurven waagerecht, aber auf sehr verschiedener Höhe. Zwei Vorbehalte gehören dazu:

- **Homogen, gepaart** liegt 2.6-mal so hoch wie bei Xu et al. Das heißt nicht, dass unser Ansatz zu viel Paarung zeigt: Xu et al. geben den Wert für das unendliche System an, und auf kleinen Gittern ist er größer. Die genauesten Rechnungen auf demselben 12×12-Gitter
  (Chen et al. 2026, arXiv:2610.30321, Tabelle S5; periodische Ränder) haben sogar 0.0043(2), in unsere Zählung umgerechnet.
- **Der Streifen hat auch ohne Paarung im Ansatz schon 0.0006.** Die Paarung hebt ihn auf 0.0013. Dass dieser Wert das Band trifft, ist also ein schwächeres Indiz, als es zunächst aussieht.

### Die Zahlen

| Zustand | 12×12 $E/N$ | $P_d^\mathrm{vert}$-Plateau | 16×8 $E/N$ | $P_d^\mathrm{vert}$-Plateau |
|---|---|---|---|---|
| homogen, ungepaart (Mittel 10 Twists) | −0.7390(6) | 0.00005 | −0.7343 | 0.00013 |
| homogen, gepaart (Mittel 10 Twists) | **−0.7416(4)** | **0.00307(6)** | −0.7368 | 0.00118(12) |
| Streifen, ungepaart | −0.7418(2) (Twist (0, 0.13)) | ~0.0006 | **−0.7469** (antiperiodisch in y, halb gefüllt) | ~0.0001 |
| Streifen, gepaart | −0.7416(3) (Twist (0, 0.13)) | **~0.0013** | −0.7467 | ~0.0002 |

- **Homogen bringt Paarung 0.0026(7)**, an 9 von 10 Twists. Verglichen ist mit dem tiefsten ungepaarten Zustand, den wir gefunden haben. Wie viel der Vergleichszustand ausmacht, zeigt diese Übersicht:

  | ungepaarter Vergleichszustand | $E/N$ | Gewinn durch Paarung |
  |---|---|---|
  | 150 Schritte kürzer trainiert als der gepaarte | −0.7356(6) | 0.0059(7) |
  | gleich lang trainiert | −0.7375(4) | 0.0041(6) |
  | **Parameter des gepaarten Zustands, Paarung entfernt** | **−0.7390(6)** | **0.0026(7)** |
  | Propagator des gepaarten, Anfangszustand des ungepaarten, 150 Schritte trainiert (kleines Vorzeichen, großer Fehler) | −0.7381(24) | 0.0035(22) |

  Das Training findet den besten ungepaarten Zustand also nicht von selbst. Ein noch tieferer würde den Gewinn weiter verkleinern, ein besser trainierter gepaarter ihn vergrößern.
- **Auf dem Streifen bringt Paarung nichts Nachweisbares.** Gegen den gleich lang trainierten Zustand waren es 0.0008(4). Nimmt man dagegen die gepaarten Parameter und entfernt nur die Paarung, liegt der Zustand bei −0.7418(2), also gleichauf: Gewinn −0.0002(4). Ohne Paarung liegt der Streifen 0.003 unter dem homogenen Zustand, mit Paarung liegen beide gleichauf. Das Plateau des gepaarten Streifens entspricht $\Delta_d\approx0.018$ (Xu: 0.017(3)), aus einem Twist.
- **Homogen gegen Streifen ist keine Rangfolge:** Homogen ist über 10 Twists gemittelt, der Streifen nur an einem gerechnet. Von Twist zu Twist schwankt die Energie um 0.001–0.002. Dazu kommt der Fehler des Ansatzes, der
  größer ist als alle diese Abstände (letzter Punkt).
- 16×8: Der halb gefüllte, ungepaarte Streifen ist der tiefste gefundene Zustand (0.010 unter dem homogenen gepaarten); Paarung darauf bringt nichts. Die homogenen Energien sind hier noch mit ungleich langem Training gerechnet, der Unterschied zwischen ihnen ist also zu groß.
- **16×16 (beide Richtungen antiperiodisch, 112+112, Parameter von 12×12 und 16×8 übernommen, nicht nachtrainiert):**

  | Zustand | $E/N$ | Paarplateau |
  |---|---|---|
  | Streifen, halb gefüllt, ungepaart | −0.7438(2) | ~0.0001 |
  | Streifen, halb gefüllt, gepaart | −0.7434(4) | ~0.0006 |
  | homogen, gepaart | −0.744(3) | ~0.004 |
  | Streifen, gefüllt | −0.7384(2) | – |
  | homogen, ungepaart | −0.7358(13) | – |

  Auch hier liegen der halb gefüllte Streifen und der homogene gepaarte Zustand gleichauf, und Paarung auf dem Streifen bringt nichts. Der große Fehler beim homogenen gepaarten Zustand kommt vom Vorzeichen (0.10). Mehr als eine Bestandsaufnahme ist das nicht: ein Rand, kein Nachtraining.
- Vergleich mit der besten bekannten variationellen Energie (12×12, periodisch): $-0.74583(2)$ bei Chen et al. 2026, $-0.74425(1)$ bei Rende et al. Unser tiefster ungepaarter Zustand hat dort $-0.7388(11)$, also 0.9 % mehr.
- Dieselbe Konkurrenz finden auch Chen et al. mit viel genaueren Zuständen: Auf 24×24 liegen Streifen und ein fast homogener gepaarter Zustand nur etwa 0.0016 auseinander.

---

## 2. Steifigkeiten

### Lokal: Streifen machen weich, Paarung ändert kaum etwas

Die lokale Steifigkeit (gleichförmiges Feld, Drude-Gewicht) ist eine obere Schranke für die superfluide. Die Fehler unten sind nur statistisch: Gegen exakte Werte auf 4×4 liegt derselbe Ansatz im Mittel 30–60 % zu hoch, auf 12×12 ist der Fehler unbekannt ([tutorial_steifigkeit.md](tutorial_steifigkeit.md), Abschnitt 11). x ist quer zu den Streifen, y entlang:

| Zustand | 12×12 $\rho_x$ / $\rho_y$ | 16×8 $\rho_x$ / $\rho_y$ |
|---|---|---|
| homogen, ungepaart (am Twist des Streifens) | 0.072 / 0.072 | 0.070 / 0.069 |
| homogen, ungepaart (Mittel 4 Twists) | 0.063 / 0.063 | 0.069 / 0.072 |
| homogen, gepaart (Mittel 10 Twists) | 0.061 / 0.060 | 0.065 / 0.063 |
| Streifen, ungepaart | 0.013 / 0.021 | −0.003 / 0.026 |
| Streifen, gepaart | 0.018 / 0.024 | 0.001 / 0.030 |

Streifen drücken die Steifigkeit von 0.07 auf 0–0.03. Ob ein Zustand gepaart ist, sieht man hier dagegen kaum: An denselben vier Twists und bei gleich langem Training sind es auf 12×12 gepaart 0.058(1), ungepaart 0.063(1).
Selbst dieser kleine Unterschied muss nicht von der Paarung kommen: Der gepaarte Zustand hat auch ein doppelt so starkes Schachbrettfeld (0.15 gegen 0.075), und das allein senkt die Steifigkeit im Mean-Field um 7 %.
(Zeile 1 und die 16×8-Werte ohne Paarung stammen von kürzer trainierten Zuständen; auf 12×12 lag ein solcher um 0.004 höher.) Das zeigt erst das quer gewellte Feld.

### Transversal: Der homogene gepaarte Zustand verdrängt das Feld

![Transversale Antwort an zehn Twists](fig/xu_twists.png){width=82%}

*Transversale Antwort des homogenen Zustands auf 12×12, Mittel aus x- und y-Richtung, an jedem der 10 Twists. Balken: statistischer Fehler. Ein Supraleiter verdrängt das Feld (positiv), ein Metall nicht.*

Die beiden Punktwolken berühren sich nicht: Der schwächste gepaarte Wert (0.007) liegt über dem stärksten ungepaarten (0.002). Mittelwerte bei der längsten Welle ($q=2\pi/12$):

| Zustand | $\rho_{T,x}$ | $\rho_{T,y}$ |
|---|---|---|
| homogen, gepaart | **+0.0153(20)** | **+0.0139(23)** |
| homogen, ungepaart | −0.0033(9) | −0.0031(7) |
| freie Elektronen | −0.006 | −0.003 |

Gepaart sind das im Mittel +0.0146(18), also 24(3) % der lokalen Steifigkeit. **Das heißt nicht, dass nur 24 % superfluid sind.** Bei einer so kurzen Welle zeigt auch ein vollständig superfluider Mean-Field-Zustand mit der Lücke unseres Ansatzes an denselben Twists nur 22(1) %. **Die Probe:** Mit doppelter Wellenlänge
müsste ein vollständiger Supraleiter mehr zeigen, etwa 44 %. Gemessen sind auf 24×6 +0.026(2) oder 42(3) %, auf 24×8 +0.026(2) oder 40(4) %, ungepaart −0.001(3) und +0.002(2). Das ist mit voller Superfluidität verträglich und liegt 6σ und 4σ über einem gleichbleibenden Viertel. Bewiesen ist volle Superfluidität damit nicht: Ist die wirksame Lücke größer als im Ansatz, passen auch Anteile ab etwa der Hälfte ([tutorial_steifigkeit.md](tutorial_steifigkeit.md), Abschnitt 4).

### Transversal auf den Streifen: kein klares Signal

Je **ein** Twist, x quer, y entlang der Streifen:

| Zustand | 12×12 $\rho_{T,x}$ | 12×12 $\rho_{T,y}$ | 16×8 $\rho_{T,x}$ | 16×8 $\rho_{T,y}$ |
|---|---|---|---|---|
| Streifen, gepaart | −0.0011(5) | +0.0046(8) | +0.0006(7) | +0.0292(7) |
| Streifen, ungepaart | −0.0039(7) | +0.0057(5) | −0.0011(3) | +0.0272(5) |
| Unterschied | +0.0028(9) | −0.0011(9) | +0.0017(8) | +0.0020(9) |

- **Die Paarung ändert $\rho_T$ um höchstens 0.003**, homogen waren es 0.018.
- **Entlang der Streifen ist $\rho_T$ schon ohne Paarung positiv.** Dort zählt deshalb nur der Unterschied zum ungepaarten Zustand. Naheliegende, nicht geprüfte Deutung: Die Streifen leiten wie einzelne Ketten, und jede Kette sieht ein gleichförmiges Feld.
- **Ausgeschlossen ist ein kleiner superfluider Anteil nicht:** Es ist nur ein Twist, und die Lücke des Streifens ist kleiner ($0.10\,t$ gegen $0.24\,t$ homogen). Die Paare sind dann größer, und eine kurze Welle zeigt noch weniger.

---

## 3. Was das für $T_c$ heißt

Das Ziel ist keine Vorhersage für Hg1201. Wir wollen zeigen, welche Mechanismen die Steifigkeit in den passenden Bereich bringen. Maßstab ist die gemessene Steifigkeit: $0.036\,t$ unterdotiert (74 K) und $0.046\,t$ optimal (97 K).

Zur Umrechnung dient $T_c=c_d\,\rho\,t$ mit $t=5350$ K. Den Faktor $c_d$ berechnet ein effektives Modell mit der gemessenen Lücke von 39 meV ([tutorial_dwelle.md](tutorial_dwelle.md)):

| Zustand | $\rho$ ($\sqrt{\rho_x\rho_y}$) | $c_d$ | $T_c$ |
|---|---|---|---|
| Hg-Parameter, homogen, 16×16, Dotierung 0.16 | 0.12 | 0.28 | ~180 K, *falls* er supraleitet |
| Xu-Punkt, homogen, gepaart, 12×12 | 0.061 | 0.41 | ~130 K (110–146 K) |
| Xu-Punkt, Streifen, gepaart, 12×12 | 0.021 | 0.61 | ~70 K (54–80 K) |
| Xu-Punkt, Streifen, gepaart, 16×8 (quer 0.001, entlang 0.030) | 0.005 | 0.78 | ~20 K, unsicher |
| *Kontrolle: gemessene Steifigkeit, unterdotiert* | 0.036 | 0.51 | ~100 K (gemessen 74 K) |
| *Kontrolle: gemessene Steifigkeit, optimal* | 0.046 | 0.46 | ~115 K (gemessen 97 K) |

(Für Wirbel zählt bei verschiedenen Richtungen das geometrische Mittel $\sqrt{\rho_x\rho_y}$, nicht das gewöhnliche. Auf 12×12 ist beides fast gleich; auf 16×8 ist der Wert klein und unsicher, weil $\rho_x=0.0010(4)$ fast null ist. In Klammern: der Bereich, wenn man Lücke und Wirbelenergie plausibel verändert. Die Kontrollzeilen zeigen, dass das effektive Modell $T_c$ um 15–35 % überschätzt.)

Die beiden gepaarten 12×12-Zustände rahmen das Experiment ein: 0.021 und 0.061 gegen gemessene 0.036, jeweils ein Faktor von etwa 1.7. Schwächere, schwankende oder nur stellenweise geordnete Streifen wären ein naheliegender Weg dazwischen. Gerechnet ist das nicht. Feste Streifen zeigt Hg1201 im Experiment nicht, nur eine kurzreichweitige Ladungsordnung unterhalb der optimalen Dotierung ([weg_hg1201_tc.md](weg_hg1201_tc.md), Abschnitt 7).

![Energie gegen lokale Steifigkeit der vier Zustände auf 12×12](fig/xu_energie_rho.png){width=78%}

*Energie gegen lokale Steifigkeit auf 12×12, tiefer ist besser. Grau: gemessene Steifigkeit von Hg1201, unterdotiert bis optimal. Volle Raute: ungepaart, gleich lang trainiert wie der gepaarte Zustand. Offene Raute: der tiefste ungepaarte Zustand; seine Steifigkeit ist nicht gemessen, er ist an derselben Stelle eingezeichnet. Balken: nur der statistische Fehler. Homogen: 10 Twists (Steifigkeit ungepaart 4), Streifen: ein Twist.*

Das Bild zeigt beides: Die gepaarten Zustände links und rechts des Bandes liegen gleich tief, und kein gerechneter Zustand liegt im Band.

**Die Mechanismen:**

1. **Streifen** senken die Steifigkeit am stärksten, auf 12×12 von 0.063 auf 0.013–0.024. Das liegt an der Ordnung von Ladung und Spin, nicht an der Paarung.
2. **Antiferromagnetische Ordnung** wirkt in dieselbe Richtung: bei Hg-Parametern auf 8×6 im Mittel 0.085 statt 0.111 (−23 %; in x −35 %, in y −8 %).
3. **Paarung** macht aus dem Drude-Gewicht eine superfluide Steifigkeit, ohne ihre Größe viel zu ändern. Das ist in einem sauberen Supraleiter bei $T=0$ auch so zu erwarten.

**Wie sicher ist die Supraleitung?**

| Zustand | Paarplateau | transversale Antwort | Einschätzung |
|---|---|---|---|
| homogen, gepaart | in der Größe der besten 12×12-Rechnungen (0.0031 gegen 0.0043) | positiv an 10 von 10 Twists, wächst mit der Wellenlänge wie erwartet | der Zustand supraleitet; für das Modell spricht der Energiegewinn, der kleiner ist als der Fehler des Ansatzes |
| Streifen, gepaart | wie Xu et al., aber halb davon schon ohne Paarung | Unterschied klein, ein Twist | schwache Indizien, kein Energiegewinn durch die Paarung |

**Was wir annehmen:** dass die ganze lokale Steifigkeit superfluid ist ($\rho_s=D$). Die lokale Zahl ist eine obere Schätzung, die transversale eine untere. Für den homogenen Zustand sind die Messungen auf 24×6 und 24×8 damit verträglich (mindestens etwa die Hälfte ist superfluid), für den Streifen ist die Annahme ungeprüft.

**Was sich nicht übertragen lässt:** Hg1201 hat $t''=0.18$ statt 0. Bei Dotierung 0.16 lagen die Streifen dort (16×16, ungepaart) über dem homogenen Zustand und hatten Steifigkeiten von 0.06–0.11. Bei Dotierung 1/8 haben wir Hg nicht gerechnet.

**Offen:** der gepaarte Streifen an weiteren Twists, 16×16 mit Nachtraining, und wie viel der Ansatz zur Steifigkeit beiträgt.

---

## Anhang: Daten und Programme

- **Abbildungen:** [code/fig_xu.py](../code/fig_xu.py), die gezeichneten Zahlen liegen in `code/ref/xu_fig.json`. Trainierte Zustände und Befehle zum Nachrechnen: [code/ref/README.md](../code/ref/README.md).
- **Rohdaten** (nicht im Repository): `data/nqs/v3060t/run`, `data/nqs/v3090x/run`, `data/nqs/vtrans/run`, `data/nqs/box_ysb`. Protokoll: [projekt_hg1201.md](projekt_hg1201.md).
- **Programmstand:** Alle Rechnungen bis 21.12.2026 liefen mit einem Code, der bis auf Kommentare, Hilfetexte und eine Abbruchmeldung dem heutigen entspricht; die Stabilisierung `VAFQMC_QR=2`, heute Voreinstellung, war damals von Hand eingeschaltet (Einzelheiten in [betrieb.md](betrieb.md)).
