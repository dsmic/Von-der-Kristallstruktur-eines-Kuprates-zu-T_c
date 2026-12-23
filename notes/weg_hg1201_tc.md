# Von der Kristallstruktur eines Kuprates zu $T_c$

Gesamttext des Projekts, Stand 22.12.2026. Er führt einmal durch die ganze Kette und verweist für jedes Glied auf ein eigenes Tutorial. Was schiefging, steht in Abschnitt 8.
Die frühere Fassung (Weg bis 21.12., nur NQS, $T_c\approx175$ K) steht in der git-Historie, Commit `6d115ed`.
Material, Modell und Fachwörter erklärt [grundbegriffe.md](grundbegriffe.md); wer neu im Thema ist, liest das am besten nach der Kurzfassung.

---

## Kurzfassung

Wir wollen verstehen, was die Übergangstemperatur eines Kuprats bestimmt, am Beispiel von HgBa$_2$CuO$_{4+\delta}$ (Hg1201, höchstes $T_c$ 97 K). Der Weg führt von der
Kristallstruktur über ein Hubbard-Modell zur Steifigkeit des Supraleiters und von dort zu $T_c$. **Es ist eine Abschätzungskette, keine kontrollierte Rechnung.**

1. **Homogen gerechnet ist das Modell zu steif.** Mit den Parametern von Hg1201 ist die Steifigkeit 0.12 $t$, gemessen sind 0.036–0.046 $t$. Einen Hinweis auf
   Supraleitung finden wir dort nicht; der Zustand verhält sich wie ein Metall. Schwache Paarung können unsere Rechnungen aber nicht ausschließen.
2. **In der Nachbarschaft liegen zwei gepaarte Zustände, die das Experiment einrahmen.** Am Punkt $U=8$, $t'=-0.2$, Dotierung 1/8 sind ein homogener und ein gestreifter Zustand
   energetisch fast gleichauf. Ihre Steifigkeiten, 0.061 und 0.021, liegen über und unter dem gemessenen Wert 0.036.
3. **Der stärkste Hebel ist die Ordnung des Grundzustands,** nicht die Feinheiten der Bandstruktur. Streifen senken die Steifigkeit um den Faktor drei.
4. **Für $T_c$ heißt das** grob 70 K (Streifen) bis 130 K (homogen) gegen gemessene 74 K an einer unterdotierten Probe.

![Übergangstemperatur gegen Steifigkeit](fig/kette_ergebnis.png){width=82%}

*Schwarze Linie: $T_c$ aus unserem effektiven d-Wellen-Modell mit der gemessenen Lücke von 39 meV. Kreise: unsere Zustände. Rauten: Hg1201, gemessen. Gepunktet: was bei s-Wellen-Paarung gälte.*

---

## 1. Die Idee und die Kette

![Die Kette](fig/kette_schema.png)

$$T_c=c\cdot\rho_s(0)\cdot t$$

Die **Steifigkeit** $\rho_s$ sagt, wie stark sich ein Supraleiter dagegen wehrt, dass die Phase seiner Cooper-Paare von Ort zu Ort verdreht wird. In zwei Dimensionen bricht die
Supraleitung zusammen, wenn thermische Schwankungen diese Phase durcheinanderbringen. Deshalb hängen $T_c$ und $\rho_s$ direkt zusammen. In den Kupraten ist $\rho_s$ klein, und
das Verhältnis $T_c/\rho_s$ ist über viele Materialien ähnlich.

**Der Vorteil dieses Wegs:** Die Steifigkeit ist die Zwischengröße, die man auch *messen* kann, nämlich über die Eindringtiefe von Magnetfeldern. Die Kette lässt sich also in der Mitte prüfen
und nicht erst am Ende.

| gemessen an Hg1201 | Steifigkeit $J/t$ | $T_c$ | $T_c/J$ |
|---|---|---|---|
| unterdotiert, Dotierung etwa 0.11 ($\lambda=176$ nm, NMR) | 0.036 | 74 K | 0.38 |
| optimal ($\lambda\approx155$ nm, interpoliert) | 0.046 (0.041–0.051) | 97 K | 0.39 |

(Die Quelle nennt die erste Probe nur „mäßig unterdotiert“. Die Dotierung 0.11 folgt aus der üblichen Parabel für $T_c$ und ist unsere Abschätzung. Unsere Rechnungen am Xu-Punkt haben 0.125.)

---

## 2. Von der Struktur zum Modell

→ [tutorial_struktur.md](tutorial_struktur.md)

Aus der gemessenen Struktur berechnet DFT die Bänder. Nur ein Band schneidet die Fermi-Energie deutlich, und eine Wannier-Funktion übersetzt es in Hüpfterme:

| | $t$ | $t'/t$ | $t''/t$ | $U/t$ |
|---|---|---|---|---|
| Hg1201 (unsere Rechnung) | 0.461 eV = 5350 K | −0.19 | +0.18 | 8, eine **Wahl** (ab initio 4–9.5) |
| Xu-Punkt (Abschnitt 4) | | −0.2 | 0 | 8 |

- **Solide:** die Hüpfterme. Drei Zahlen geben das Band mit höchstens 0.16 eV Fehler wieder, und die Rechnung ist in 17 Minuten wiederholbar.
- **Schwach:** $U$. Unser eigenes cRPA konvergiert nicht.
- **Folge:** Ein $t$ mehr in $U$ senkt die Steifigkeit um etwa 11 %, ein kleineres $t''/t$ (0.08 statt 0.18) um etwa 16 %. Ganz ohne $t''$, wie am Xu-Punkt, dürfte es mehr sein: Bei freien Elektronen sind es 26 %.

---

## 3. Hg-Parameter: zu steif, kein Hinweis auf Supraleitung

→ [tutorial_steifigkeit.md](tutorial_steifigkeit.md), [tutorial_vafqmc.md](tutorial_vafqmc.md), [tutorial_nqs.md](tutorial_nqs.md), [tutorial_schaleneffekt.md](tutorial_schaleneffekt.md)

Zwei sehr verschiedene Methoden geben für den homogenen Zustand bei Dotierung um 0.16 dieselbe Größenordnung:

| Gitter | NQS | VAFQMC |
|---|---|---|
| 12×6 (antiperiodisch in x, 30+30) | 0.121(3) | 0.111(1) |
| 16×8, x-Richtung | 0.101(2) | 0.110(1) |
| 16×16 | – | 0.120 |

Das ist 2.6-mal so viel wie gemessen. Und es kommt schlimmer: **Nichts deutet darauf hin, dass dies die Steifigkeit eines Supraleiters ist.**

- Ein Twist misst zunächst das *Drude-Gewicht*. Auch ein perfektes Metall hat eines.
- Mit und ohne Paarung im Ansatz kommt derselbe Wert heraus.
- Zwingt man dem VAFQMC-Zustand auf 12×6 eine starke Paarung auf, steigt die Energie. Über *schwache* Paarung sagt diese Rechnung nichts: Dort ist der Nachteil nicht größer als ein bekannter Fehler des Verfahrens ([vafqmc_bcs_12x6.md](vafqmc_bcs_12x6.md)).

Auch das gemessene Drude-Gewicht im normalen Zustand (Optik, 300 K) ist mit 0.064 $t$ schon halb so groß wie unseres. Der homogene Zustand des Modells ist also zu gut leitend, noch bevor Supraleitung
ins Spiel kommt.

---

## 4. Suche nach Supraleitung: der Xu-Punkt

→ [ergebnisse_xu_punkt.md](ergebnisse_xu_punkt.md)

Um die Steifigkeit eines *Supraleiters* zu messen, braucht man erst einen. Ein naheliegender Kandidat aus der Literatur (Roth et al., $U=4$, 12×12) erwies sich als Schaleneffekt: Bei offener Schale paart fast jede
Kleinigkeit, bei geschlossener bleibt nichts übrig.

Fündig wurden wir an dem Punkt, für den Xu et al. (Science 2024) Supraleitung zusammen mit Streifen berichten: $U=8$, $t'=-0.2$, $t''=0$, Dotierung 1/8. Er unterscheidet sich von Hg1201 bei gleicher
Dotierung nur durch das fehlende $t''$. Auf 12×12 gibt es dort **zwei fast gleich tiefe gepaarte Zustände** (wie ein Streifen aussieht, zeigt [ergebnisse_xu_punkt.md](ergebnisse_xu_punkt.md), Abschnitt 1):

| Zustand | $E/N$ | Paarplateau | $\rho$ lokal | $\rho$ transversal |
|---|---|---|---|---|
| homogen, ungepaart | −0.7390 | 0.00005 | 0.063 | −0.003(1) |
| **homogen, gepaart** | **−0.7416** | 0.0031 | **0.061** | **+0.015(2)** |
| Streifen, ungepaart | −0.7408 | ~0.0006 | 0.017 | siehe Text |
| **Streifen, gepaart** | **−0.7416** | 0.0013 | **0.021** | siehe Text |

(homogen: Mittel über 10 Twists, lokal ungepaart über 4; „ungepaart“ fasst drei verwandte Zustände zusammen: die Energie vom tiefsten, die lokale Steifigkeit vom gleich lang trainierten, Plateau und transversale Antwort von einem kürzer trainierten; Streifen: ein Twist, Mittel aller Auswertungen; $\rho$: Mittel aus x und y. Die Energien sind auf etwa 0.0004 genau, dazu kommt der Fehler des Ansatzes von mehreren Tausendsteln. Die beiden gepaarten Zustände lassen sich also nicht ordnen. Auch viel genauere Rechnungen finden Streifen und einen fast homogenen gepaarten Zustand nur etwa 0.0016 auseinander (24×24; Chen et al. 2026, arXiv:2610.30321).)

**Wie sicher ist die Supraleitung?**

- *Homogen, gepaart:* Dieser Zustand ist supraleitend. Er verdrängt ein quer gewelltes Feld an allen 10 Twists und hat ein Paarplateau. Das zeigt aber zunächst nur, dass unsere Rechnung die Paarung nicht zerstört, denn wir haben sie in den Ansatz hineingeschrieben. Ob das *Modell* supraleitet, entscheidet die Energie.
- *Die Energie spricht dafür, aber nicht zwingend.* Der gepaarte Zustand liegt 0.0026(7) $t$ pro Platz unter dem tiefsten ungepaarten, den wir gefunden haben, an 9 von 10 Twists. Unser Ansatz liegt allerdings insgesamt mehrere Tausendstel über der besten bekannten Energie; ein besserer Ansatz könnte den Unterschied verändern. Beim Streifen sind es nur 0.0008(4) $t$.
- Von der lokalen Steifigkeit sind transversal nur 24 % sichtbar. Das spricht nicht gegen volle Superfluidität: Auf 12×12 sieht man auch bei einem vollständig superfluiden Zustand mit der Lücke unseres Ansatzes nicht mehr. Mit doppelter Wellenlänge steigt der Anteil auf 42(3) % (24×6) und 40(4) % (24×8), erwartet wären 44 %. Lässt man die Lücke offen, passen auch superfluide Anteile ab etwa der Hälfte ([tutorial_steifigkeit.md](tutorial_steifigkeit.md), Abschnitt 4).
- *Streifen, gepaart:* schwächere Indizien. Das Paarplateau trifft den Wert von Xu et al., die transversale Antwort ändert sich durch die Paarung kaum.

Auf dem kleineren 16×8 gewinnt ein halb gefüllter Streifen ohne nennenswerte Paarung. Welche Streifen überhaupt passen, hängt vom Gitter ab. Das ist eine echte Schwäche endlicher Zellen.

---

## 5. Von der Steifigkeit zu $T_c$

→ [tutorial_dqmc.md](tutorial_dqmc.md), [tutorial_dwelle.md](tutorial_dwelle.md)

- **s-Welle:** exakt mit DQMC am attraktiven Modell bestimmt, $c=0.90(5)$, bei zwei Dichten gleich und gleich dem klassischen XY-Modell.
- **d-Welle:** $c_d$ ist kleiner, weil es in vier Richtungen keine Lücke gibt und schon weit unter $T_c$ ungepaarte Elektronen entstehen. Es ist auch keine Konstante: Je kleiner die Steifigkeit gegenüber der Lücke, desto näher kommt
  $c_d$ dem s-Wellen-Wert. Wir bestimmen es aus einem effektiven Modell mit der gemessenen Lücke.

Mit der *gemessenen* Steifigkeit gibt das effektive Modell 100 K statt 74 K und 115 K statt 97 K. Dieses Glied überschätzt $T_c$ also um 15–35 %.

---

## 6. Ergebnis

| Zustand | $\rho/t$ | $c_d$ | $T_c$ |
|---|---|---|---|
| Hg-Parameter, homogen | 0.12 | 0.28 | ~180 K, *falls* er supraleiten würde |
| Xu-Punkt, homogen gepaart | 0.061 | 0.41 | ~130 K (110–146 K) |
| Xu-Punkt, Streifen mit Paarung | 0.021 | 0.61 | ~70 K (54–80 K) |
| **Hg1201 gemessen, unterdotiert** | **0.036** | | **74 K** |
| **Hg1201 gemessen, optimal** | **0.046** | | **97 K** |

(In Klammern: der Bereich, wenn man Lücke und Wirbelenergie im effektiven Modell plausibel verändert.)

Der belastbarste Vergleich braucht $c$ gar nicht: Die berechneten Steifigkeiten 0.061 und 0.021 rahmen die gemessene 0.036 ein, jeweils mit einem Faktor von etwa 1.7.

**Was das bedeutet und was nicht:**

- Es ist **keine Vorhersage** von $T_c$ für Hg1201. Die gepaarten Zustände haben wir an einem Nachbarpunkt des Modells gefunden, nicht bei den Hg-Parametern selbst.
- Es zeigt, **welche Mechanismen** die Steifigkeit in den richtigen Bereich bringen können.

---

## 7. Die Mechanismen

| Mechanismus | Wirkung auf $\rho$ | Beleg |
|---|---|---|
| **Streifen** | 0.063 → 0.017 (Faktor 4 ohne, Faktor 3 mit Paarung) | Xu-Punkt, 12×12 |
| Antiferromagnetische Ordnung | 0.120 → 0.079 (−35 %) | Hg-Parameter, 8×6 |
| Stärkeres $U$ | etwa −11 % pro $t$ | Hg-Parameter, 12×6 |
| Paarung | ändert $\rho$ kaum (gepaart 8(3) % weicher, was auch am doppelt so starken Schachbrettfeld dieses Zustands liegen kann), macht es aber superfluid | Xu-Punkt, 12×12 |

Ein naheliegendes Bild ist, dass reales Hg1201 zwischen unseren beiden Zuständen liegt: mit schwächeren, schwankenden oder nur stellenweise geordneten Streifen. Das ist eine Vermutung, gerechnet haben
wir es nicht.

---

## 8. Umwege, und was wir daraus gelernt haben

| Was geschah | Lehre |
|---|---|
| Drude-Gewicht lange für die superfluide Steifigkeit gehalten | immer mit einem ungepaarten Zustand vergleichen |
| Paarplateau im NQS als Hinweis auf Supraleitung gelesen | der Ansatz bevorzugt Paarung; ein Plateau allein beweist nichts |
| „Supraleitung“ am Roth-Punkt | offene Schale; nur geschlossene Schalen vergleichen |
| Steifigkeit aus Energiedifferenzen: 0.077 statt 0.101 | Strom an einem einzigen Zustand messen |
| erster cRPA-Wert für $U$ passte zur Literatur | war nicht konvergiert; Übereinstimmung ist kein Ersatz für einen Konvergenztest |
| $T_c$ für d-Welle mit dem s-Wellen-Faktor 0.9 gerechnet | $c$ hängt von der Paarung ab; besser direkt die Steifigkeit vergleichen |
| Zustand ohne komplexen Backflow im Twist „eingefroren“ | der Ansatz muss die Antwort darstellen können |
| Flussperiode $h/2e$ als Nachweis (NQS) bei $U=8$ falsch positiv | jeden Nachweis erst an einem bekannten Fall prüfen |
| Teilchenzahl-Projektion rastete auf falscher Zahl ein | genug Stützstellen ($N_q=16$) und Zentrierung |

---

## 9. Was trägt, und was nicht

| Glied | Vertrauen | Grund |
|---|---|---|
| Hüpfterme | hoch | stabil, reproduzierbar, im Bereich der Literatur |
| $U$ | niedrig | eine Wahl; ab initio nur auf 4–9.5 $t$ eingegrenzt |
| Steifigkeit eines *gegebenen* Zustands | gut | zwei Methoden stimmen auf etwa 10 % überein; Test gegen ED +5 % |
| *welcher* Zustand gewinnt | niedrig | Abstände um 0.001 $t$ pro Platz, stark vom Gitter abhängig |
| Supraleitung, homogen | mittel | mehrere Indizien, ein $q$, ein Gitter |
| Supraleitung, Streifen | niedrig bis mittel | Paarplateau, sonst wenig |
| Faktor $c$, s-Welle | hoch | exakt, zwei Dichten |
| Faktor $c_d$, d-Welle | mittel | Modell, etwa ±20 %; Kontrolle liegt 15–35 % zu hoch |

**Systematisch fehlt dem Modell:** Wechselwirkung zwischen Nachbarn, Unordnung, Gitterschwingungen, Kopplung zwischen den Ebenen (hebt $T_c$ um höchstens etwa 10 %).

---

## 10. Offen

1. **Superfluider Anteil bei kleinerem $q$:** Der sichtbare Anteil steigt wie erwartet, von 24(3) % auf 12×12 auf 42(3) % (24×6) und 40(4) % (24×8). Belegt ist damit mindestens etwa die Hälfte; mehr zeigen erst noch längere Wellen.
2. **Streifen mit Paarung** bei weiteren Twists und auf größeren Zellen.
3. **Hg-Parameter bei Dotierung 1/8:** Überlebt der Streifen mit $t''=0.18$? Zurückgestellt.
4. **Zwischenzustände:** schwache oder schwankende Streifen.
5. **$c_d$ für gestreifte Zustände,** mit der Lücke des jeweiligen Zustands.

Ausführliche Liste: [offene_fragen.md](offene_fragen.md).

---

## Anhang A: Was wir gegen was geprüft haben

**NQS gegen exakte Diagonalisierung (alle 4×4, eigene ED):**

| System | Größe | NQS | ED | Urteil |
|---|---|---|---|---|
| $U=-4$, 4+4 | $E$ / $\rho$ | −26,9180 / 0,134(3) | −26,91954 / 0,1326 | bestanden ($6\cdot10^{-5}$, 1 %) |
| $U=-4$, 7+7 (kleines Modell) | $E$ / $\rho$ | −41,4669 / 0,160 | −41,4763 / 0,146 | $\rho$ +10 %, Twists schlechter konvergiert |
| $U=8$, 5+5 | $E$ / $\rho$ | −17,498 / 0,142 | −17,510 / 0,133 | bestanden (+5–7 %) |
| $U=8$, 8+8 (Mott) | $\rho$ | −0,017(4) | −0,019 | bestanden (Relaxation > 100 % der Schranke) |
| $U=8$, 7+7 | $E$ | 2,9 % daneben | entartet | ungeeignet als Test |
| Byers–Yang 5+5, $\theta=\pi$ | $E$ im Sektor | $U=-4$: 0,002 daneben; $U=8$: 0,16–0,48 | | $U=-4$ bestanden, $U=8$ falsch positiv |
| Phasen-Features / CNN (lineare Antwort) | Relaxation | 20–25 % / 44 % | 100 % | Methode verworfen |
| Quasiteilchen 5+4, 6+5 | $E$ | 0,016–0,022 daneben | | brauchbar |

Ohne ED, aber exakt: Stromoperator bei $U=0$ (4×4, 3,09705), Quasiteilchenansatz bei $U=0$ auf 12×6 ($<2\cdot10^{-4}$).

**NQS und übrige Methoden gegen Literatur und untereinander:**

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
| Streifen bei $t'=0$ (Xu et al. 2024) | DMRG 32×4: gefüllte Streifen; NQS-Torus: keine Streifen, Paarplateau | Streifen, keine SC | NQS-Ansatz stellt Streifen schlecht dar; VAFQMC findet sie (16×16) |
| $\rho$, Hg homogen, gegen Experiment | 0,12 (16×16) | $J\approx0{,}046$ aus $\lambda_{ab}\approx155$ nm (μSR, NMR; interpoliert auf optimal) | 2,6× zu hoch |

**VAFQMC:**

| Prüfung | Unser Wert | Referenz | Urteil |
|---|---|---|---|
| 4×4, 5+5, $U=8$ | −17,489(13) | ED −17,510 | bestanden |
| 16×16, $t'=0$, Streifen | −0,75803(9) pro Platz | Sorella −0,75865 | 0,08 % darüber |
| 8×8, $U=-4$, $n=7/8$, BCS projiziert | −166,41(3) | AFQMC −166,479(5) | 0,04 % darüber |
| Flussperiode $h/2e$, attraktiv 8×8 | zwei Zweige, Kreuzung bei $\pi/2$ | exakt erwartet | bestanden |
| 12×12, $U=4$ (Roth-Punkt) | −1,0781(2) pro Platz | Roth −1,0751(1) | unser Wert tiefer |
| 12×12, $U=8$ (Xu-Punkt, PBC) | −0,7345(8) pro Platz | Rende −0,74425(1) | 1,3 % darüber |
| Twist, Steifigkeit, Streifen im BCS-Ansatz | | exakte Tests bei $U=0$ und im Fock-Raum | $10^{-7}$ bis $10^{-17}$ |

**DQMC:** freie Fermionen auf $10^{-5}$, ED auf 4×2 mit $\chi^2$/Freiheitsgrad 1,16, $T_c$ gegen Literatur ([tutorial_dqmc.md](tutorial_dqmc.md), Abschnitt 7).

## Anhang B: Wo was steht

| Frage | Datei |
|---|---|
| einzelne Glieder der Kette | die Tutorials, siehe Abschnitte 2–5 |
| Zahlen zum Xu-Punkt | [ergebnisse_xu_punkt.md](ergebnisse_xu_punkt.md) |
| alle Rechnungen | [laeufe_vafqmc.md](laeufe_vafqmc.md), [laeufe_index.md](laeufe_index.md) |
| Entscheidungen und Begründungen | [entscheidungen.md](entscheidungen.md) |
| Logbuch | [projekt_hg1201.md](projekt_hg1201.md) |
| Abbildungen dieses Texts | `code/fig_kette.py` |

## Quellen (Auswahl)

Vollständige Liste mit DOI, auch zur Software: [literatur.md](literatur.md).

- M. Hirayama et al., PRB 98, 134501 (2018) – ab initio Parameter.
- H. Xu et al., Science 384 (2024), arXiv:2303.08376 – Streifen und Supraleitung im Hubbard-Modell.
- I. M. Vishik et al., PRB 89, 195141 (2014) – ARPES-Lücke Hg1201.
- D. Wu et al., Science 386, 296 (2024), „Variational benchmarks for quantum many-body problems“ (varbench) – Referenzenergien 16×16.
- S. Sorella, arXiv:2101.07045 – VAFQMC, Phasendiagramm bei $U=8$.
- H. Shang, J. Yang, arXiv:2611.16430 (2026) – Multi-Referenz-VAFQMC: Streifen bei $t'=0$ und $-0{,}2$, keine aufgelöste ODLRO.
- Zhong, Li, Han, PRB 84, 024522 (2011); Mayr, Alvarez, Şen, Dagotto, PRL 94, 217001 (2005); Eckl, Scalapino, Arrigoni, Hanke, PRB 66, 140510 (2002) –
  Phasen-Quasiteilchen-Modelle.
- P. A. Lee, X.-G. Wen, PRL 78, 4111 (1997) – aus dem Gedächtnis.
- C. Panagopoulos et al., cond-mat/9903117; A. M. Mounce et al., arXiv:1304.6415 – Eindringtiefe von Hg1201 (μSR, NMR).
- E. van Heumen et al. 2007 – Optik an Hg1201 (Drude- und superfluides Gewicht).
- C. Roth et al., arXiv:2511.07566; R. Rende, L. L. Viteritti, A. Georges, arXiv:2608.12465 – NQS-Vergleichsrechnungen.
