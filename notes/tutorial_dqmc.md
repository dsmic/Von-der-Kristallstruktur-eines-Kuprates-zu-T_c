# DQMC und der Faktor c: von der Steifigkeit zur Übergangstemperatur

Teil der Kette „Struktur → $T_c$“ ([weg_hg1201_tc.md](weg_hg1201_tc.md)). Geschwister: [tutorial_vafqmc.md](tutorial_vafqmc.md) und
[tutorial_nqs.md](tutorial_nqs.md) für die Steifigkeit des Grundzustands. Optionen stehen im Kopf von `code/jl/run_ahm.jl`. Stand 22.12.2026.
Begriffe und Abkürzungen erklärt [grundbegriffe.md](grundbegriffe.md).

---

## 1. Wozu DQMC in der Kette

VAFQMC und NQS liefern die Steifigkeit am absoluten Nullpunkt, $\rho_s(0)$. Gesucht ist eine Temperatur. Dazwischen steht der Faktor $c$:

$$T_c=c\cdot\rho_s(0)\cdot t .$$

$c$ sagt, wie weit $\rho_s$ mit steigender Temperatur abnimmt, bis die Supraleitung zusammenbricht. Dafür braucht man eine Rechnung bei endlicher
Temperatur. DQMC (Determinanten-Quanten-Monte-Carlo) kann das exakt bis auf statistische Fehler, aber nur, wenn kein Vorzeichenproblem auftritt.

Das ist beim **attraktiven** Hubbard-Modell ($U<0$) der Fall. Es ist nicht unser Kupratmodell: Es paart in der s-Welle. Dafür ist es dort
zweifelsfrei supraleitend und exakt lösbar. Wir benutzen es für zwei Dinge:

1. **$c$ für s-Wellen-Paarung bestimmen**, und
2. **die anderen Methoden eichen:** Die NQS-Steifigkeit wurde zuerst hier geprüft.

> **Das Wichtigste vorweg:** Das Ergebnis $c\approx0.9$ gilt für s-Wellen-Paarung. Für Kuprate mit d-Welle ist $c$ deutlich kleiner und keine Konstante
> (Abschnitt 8). Wer 0.9 in die Kuprat-Kette einsetzt, überschätzt $T_c$ um einen Faktor von etwa 1.5 bis 3.

---

## 2. DQMC von Grund auf

### 2.1 Zustandssumme in Zeitscheiben

Bei der Temperatur $T=1/\beta$ sind alle Mittelwerte durch $Z=\mathrm{Tr}\,e^{-\beta H}$ bestimmt. Man teilt $\beta$ in $M$ Scheiben der Breite $\Delta\tau$ und trennt in
jeder Scheibe Hüpfen und Wechselwirkung. Der Fehler dieser Trennung (Trotter-Fehler) ist proportional zu $\Delta\tau^2$ und lässt sich herausrechnen.

### 2.2 Hilfsfelder

Die Wechselwirkung macht das Problem schwer. Wie bei VAFQMC ersetzt man sie durch eine Summe über Hilfsfelder $s_{i,l}=\pm1$, eines pro Platz und
Zeitscheibe. Für jede feste Feldkonfiguration bewegen sich die Elektronen unabhängig in einem äußeren Potential, und die Spur über die Elektronen
lässt sich exakt ausrechnen:

$$Z=\sum_{\{s\}}\det M_\uparrow(s)\,\det M_\downarrow(s).$$

Die Summe über die Felder macht Monte Carlo. Der Unterschied zu VAFQMC: DQMC durchläuft die *ganze* imaginäre Zeit von 0 bis $\beta$ und hat keine
Variationsparameter. Es gibt keinen Ansatz, der falsch sein könnte.

### 2.3 Warum das Vorzeichen bei $U<0$ verschwindet

Monte Carlo braucht Gewichte, die nicht negativ sind.

- **$U<0$ (Anziehung):** Das Hilfsfeld koppelt an die *Ladung* $n_\uparrow+n_\downarrow$. Beide Spins sehen dasselbe Potential, also ist
  $\det M_\uparrow=\det M_\downarrow$, reell, und das Produkt ein Quadrat. Das Gewicht ist nie negativ, bei jeder Dichte und Temperatur.
- **$U>0$ (Abstoßung):** Das Feld koppelt an den *Spin* $n_\uparrow-n_\downarrow$. Die Spins sehen entgegengesetzte Potentiale, das Produkt kann negativ werden. Nur bei
  Halbfüllung und $t'=0$ rettet eine Symmetrie. Mit Dotierung fällt das mittlere Vorzeichen exponentiell mit $\beta$ und der Gittergröße.

Deshalb gibt es im Projekt keine DQMC-Rechnung für die Kuprat-Parameter.

---

## 3. Der Kosterlitz–Thouless-Übergang

In einem Supraleiter haben alle Paare dieselbe Phase; man kann sie sich als Pfeil an jedem Ort vorstellen. In zwei Dimensionen zerstört Wärme diesen Gleichtakt durch **Wirbel**: Punkte, um die sich die Pfeile einmal ganz herumdrehen.

![Phasenpfeile um einen einzelnen Wirbel und um ein Paar aus Wirbel und Gegenwirbel](fig/dqmc_wirbel.png){width=80%}

*Pfeile: Phase der Paare. Je dunkler der Untergrund, desto mehr Energie steckt dort in der Verdrehung. Links ein einzelner Wirbel (blauer Punkt), rechts ein Wirbel und ein Gegenwirbel (offener Kreis).*

Ob einzelne Wirbel vorkommen, entscheidet eine kurze Abschätzung auf einem Gitter der Länge $L$ (in Plätzen):

- **Kosten:** Die Verdrehung reicht bis zum Rand, die Energie ist etwa $\pi\rho_s\ln L$.
- **Gewinn:** Der Wirbel kann an $L^2$ Orten sitzen, das ist eine Entropie von $\ln L^2=2\ln L$. Sie zählt mit dem Gewicht $T$.
- **Bilanz:** $F=(\pi\rho_s-2T)\,\ln L$.

Solange $\pi\rho_s>2T$ ist, lohnt sich ein einzelner Wirbel nicht. Es gibt dann nur eng gebundene Paare aus Wirbel und Gegenwirbel, die sich von weitem aufheben, und der Gleichtakt bleibt erhalten. Fällt $\rho_s$ unter $2T/\pi$, lösen sich die Paare auf, und die Supraleitung ist
weg. Die Steifigkeit läuft deshalb nicht sanft aus, sondern springt am Übergang von einem festen Wert auf null:

$$\rho_s(T_c)=\frac{2}{\pi}\,T_c .$$

Das ist der Übergang von Kosterlitz und Thouless. Der Wert $2/\pi$ hängt nicht vom Material ab. Einzusetzen ist die Steifigkeit bei $T_c$, die durch Wärme und Wirbelpaare schon kleiner ist als $\rho_s(0)$.

Das Rezept folgt direkt daraus: $\rho_s(T)$ messen, die Gerade $2T/\pi$ einzeichnen, den Schnittpunkt ablesen. Auf endlichen Gittern ist der Sprung
verschmiert, und der Schnittpunkt liegt etwas zu hoch. Er wandert mit wachsendem Gitter langsam (logarithmisch) nach unten.

$c=T_c/\rho_s(0)$ ist dann nur noch eine Division. Trägt man $\rho_s(T)/\rho_s(0)$ gegen $T/\rho_s(0)$ auf, liest man $c$ direkt an der Achse ab (Abbildung in Abschnitt 8).

---

## 4. Ein Beispiel zum Nachrechnen: 4×2 gegen exakte Werte

Auf 4×2 Plätzen lässt sich das Modell vollständig diagonalisieren. Damit prüft man den Code und sieht den Trotter-Fehler.

```bash
bash code/tut_dqmc_runs.sh            # vier Läufe, je etwa eine Minute
python code/tut_dqmc_compare.py       # Vergleich mit ED
```

Ohne eigene Läufe (und ohne Julia) zeigt das zweite Skript den Vergleich mit unseren gespeicherten Ergebnissen.

Ein einzelner Lauf sieht so aus:

```bash
julia --project=code/jl code/jl/run_ahm.jl -4.0 -0.5 4 2 2.0 0.05 2000 20000 40 1 data/tut_dqmc
#                                          U    mu  Lx Ly beta dtau therm meas bins ID  Ordner
```

Mit einer zwölften Zahl am Ende (Zieldichte $n$) regelt das Programm $\mu$ selbst nach. So laufen alle Produktionsrechnungen.

**Ergebnis bei $\beta=2$** ($U=-4$, $\mu=-0.5$):

| Größe | $\Delta\tau=0.1$ | $\Delta\tau=0.05$ | extrapoliert | exakt |
|---|---|---|---|---|
| Dichte $n$ | 0.6524(25) | 0.6497(24) | 0.6489(33) | 0.6511 |
| Doppelbesetzung | 0.2242(11) | 0.2217(10) | 0.2209(14) | 0.2221 |
| kinetische Energie $\langle -k_x\rangle$ | 0.5967(16) | 0.5954(17) | 0.5949(24) | 0.5933 |
| Paarstruktur $P_s$ | 1.461(11) | 1.449(8) | 1.445(11) | 1.440 |
| Stromantwort $\Lambda_L$ | 0.5859(17) | 0.5927(17) | 0.5949(24) | 0.5933 |

- **Das Vorzeichen** ist in jedem Lauf exakt 1.
- **Der Trotter-Fehler** ist an $\Lambda_L$ zu sehen: Bei $\Delta\tau=0.1$ liegt der Wert 4σ daneben, bei 0.05 stimmt er. Extrapoliert wird mit
  $(4X_{0.05}-X_{0.1})/3$, weil der Fehler mit $\Delta\tau^2$ geht.
- Extrapoliert liegen alle zwölf Vergleiche ($\beta=2$ und 4) innerhalb von 1.3σ.

Eine Falle dieses kleinen Gitters: In der Richtung mit nur zwei Plätzen zählt das Programm Bindungen anders. **Steifigkeiten nur mit mindestens vier Plätzen
in beiden Richtungen messen.**

---

## 5. Zwei Schätzer für die Steifigkeit

Die Steifigkeit ist die Differenz zweier Terme: Die kinetische Energie gibt an, wie stark ein Vektorpotential das System höchstens verändern kann,
die Strom-Strom-Antwort $\Lambda$ zieht ab, was die Elektronen durch Umordnen ausgleichen. $\Lambda$ lässt sich auf zwei Arten auswerten:

| Schätzer | Formel | in der Auswertung | Bedeutung |
|---|---|---|---|
| gleichförmig | $\tfrac14\big[\langle-k_x\rangle-\Lambda(q=0)\big]$ | `rho_s0` | Antwort auf einen Twist |
| transversal | $\tfrac14\big[\Lambda_L-\Lambda_T(q_{\min})\big]$ | `rho_s` | Meißner-Antwort beim kleinsten $q=2\pi/L$ |

Im unendlichen System sind beide gleich. Auf unseren Gittern nicht:

![Steifigkeit und Schätzer im Vergleich](fig/dqmc_rho_T.png)

*$U=-4$, $n=1/2$. Links: gleichförmige Steifigkeit gegen Temperatur; der Schnitt mit der gestrichelten Geraden gibt $T_c$. Rechts: Verhältnis des transversalen
zum gleichförmigen Schätzer.*

Der transversale Schätzer sieht auf 8×8 nur etwa 70–75 % der Steifigkeit und nähert sich erst mit wachsendem Gitter. Der Grund ist die endliche
Ausdehnung der Cooper-Paare: Ändert sich das Feld auf dieser Länge schon merklich, reagiert der Supraleiter schwächer.

**Das ist mehr als eine technische Fußnote.** Das System ist hier sicher supraleitend, und trotzdem fehlt in der transversalen Antwort ein Teil. Denselben
Effekt sehen wir am Xu-Punkt, dort noch stärker ([tutorial_steifigkeit.md](tutorial_steifigkeit.md), Abschnitt 4).

Für $T_c$ und $c$ verwenden wir den gleichförmigen Schätzer. Am Übergang auf $L\le12$ unterscheiden sich die Schnittpunkte um etwa 10 %. Das ist mehr als jeder
statistische Fehler.

---

## 6. Von $\rho_s(T)$ zum Faktor c

Produktion: $U=-4$, $\Delta\tau=0.05$, Gitter 8×8 bis 16×16, auf 16×16 mit 4–8 unabhängigen Kopien.

**Dichte $n=1/2$.** Der Schnittpunkt liegt auf 8×8 bis 12×12 bei 0.133–0.136, auf 16×16 bei 0.127. Er wandert also noch.

- Obere Grenze: 0.127, der Schnittpunkt auf dem größten Gitter.
- Untere Grenze: 0.115. Bei dieser Temperatur liegt die Steifigkeit auf allen Gittern klar über der Geraden.
- Daraus $T_c=0.121(6)$.
- $\rho_s(0)=0.135(5)$ aus 8×8 bei $\beta=12.5$ bis 25, wo sich nichts mehr ändert.

**Dichte $n=7/8$.** Schnittpunkte 0.157, 0.152 und 0.150 auf $L=8$, 12, 16. Mit der erwarteten Form $T(L)=T_c+a/\ln^2 L$ folgt $T_c=0.141(4)$, dazu $\rho_s(0)=0.157(4)$.

| Dichte | $T_c$ | $\rho_s(0)$ | $c=T_c/\rho_s(0)$ |
|---|---|---|---|
| 1/2 | 0.121(6) | 0.135(5) | **0.90(5)** |
| 7/8 | 0.141(4) | 0.157(4) | **0.90(4)** |
| klassisches XY-Modell | | | 0.893 |

Obwohl $T_c$ und $\rho_s$ um etwa 16 % verschieden sind, ist $c$ gleich, und es ist der Wert des klassischen XY-Modells. Der Grund: In der s-Welle hat jede
Anregung eine Lücke, einzelne Elektronen spielen unterhalb von $T_c$ kaum eine Rolle. Zerstört wird die Supraleitung allein durch Schwankungen der *Phase*, und die
beschreibt das XY-Modell.

---

## 7. Prüfungen und Fallstricke

| Prüfung | Ergebnis |
|---|---|
| $U=0$ gegen exakte freie Fermionen, 4×4 | Übereinstimmung auf $10^{-5}$ und besser; legt Normierung und Spinsumme fest |
| $U=-4$ gegen ED, 4×2, drei Temperaturen | $\chi^2$/Freiheitsgrad 1.16 nach Extrapolation |
| $T_c$ gegen Fontenele et al. 2022, $n=1/2$ | dort 0.133(2) auf $L=14$–16; unsere Gitter bis 12 geben 0.133–0.136, 16×16 aber 0.127 |
| $T_c$ gegen He et al. 2026 | dort 0.1420(7) bei $n\approx0.8$ und bis 64×64; wir 0.141(4) bei $n=7/8$ |

| Symptom | Ursache | Abhilfe |
|---|---|---|
| Werte um 1–2 % verschoben | Trotter-Fehler | $\Delta\tau=0.05$ oder extrapolieren |
| $T_c$ zu hoch | endliche Größe | mehrere $L$; ein einzelnes Gitter liefert nur eine obere Grenze |
| Steifigkeit hängt vom Schätzer ab | endliches $q$ (Abschnitt 5) | beide mitführen, den gleichförmigen für $T_c$ |
| einzelne Kopien liegen weit daneben | seltene Ausreißer in $\Lambda$ | mehrere unabhängige Kopien, Mittelwert mit Median vergleichen |
| Warnung „Numerical instability“ | Rundungsfehler im Produkt vieler Zeitscheiben | `smoqy_read.stability` prüfen; einzelne Ereignisse um $10^{-6}$ sind harmlos |
| $T_c$ aus der Paarkorrelation passt nicht | Skalenbereich erst ab etwa $L=32$ erreicht | Steifigkeit verwenden |
| Anpassung der KT-Formel (Weber–Minnhagen) schlecht | $L=8$–16 ist zu wenig Spannweite | Grenzen angeben statt Scheingenauigkeit |

**Rechenzeit:** Sie wächst etwa mit $N^3\beta$. Auf dem i9 brauchte 8×8 bei $\beta=10$ gut 7 Stunden für 60 000 Messungen, eine 16×16-Kopie bei $\beta=8$ knapp 22 Stunden für
6000. Jeder Lauf nutzt einen Kern; bis zu 24 laufen nebeneinander. Für die GPU-Box lohnt es sich nicht, sie ist in doppelter Genauigkeit zu langsam.

---

## 8. Von der s-Welle zur d-Welle: warum 0.9 nicht übertragbar ist

In einem d-Wellen-Supraleiter verschwindet die Lücke in vier Richtungen, den Knoten. Dort kostet es fast keine Energie, ein Paar aufzubrechen. Schon
weit unter $T_c$ gibt es deshalb ungepaarte Elektronen, die $\rho_s$ linear mit der Temperatur abbauen. Die Kurve trifft die Gerade viel früher:

![Der Faktor c für s- und d-Welle](fig/dqmc_faktor_c.png){width=70%}

*Steifigkeit und Temperatur, beide geteilt durch $\rho_s(0)$. Der Schnittpunkt mit der Geraden zeigt auf der waagerechten Achse direkt $c$. Blau und grün: DQMC auf
16×16; die zwei Dichten fallen aufeinander. Orange: effektives d-Wellen-Modell auf 48×48 mit größter Lücke $0.20\,t_{\rm eff}$. Der blaue und der grüne Schnitt liegen bei 0.94–0.96,
nach Extrapolation in der Gittergröße bei 0.90.*

**Direkt rechnen können wir das nicht.** Bei $U>0$ verhindert das Vorzeichen DQMC, und auf erreichbaren Clustern ist der Abstand der Energieniveaus größer als die
d-Wellen-Lücke. Die Knoten wären gar nicht sichtbar, und man bekäme fälschlich den s-Wellen-Wert.

**Das effektive Modell** (ausführlich: [tutorial_dwelle.md](tutorial_dwelle.md)) trennt deshalb die beiden Vorgänge: Elektronen mit fester d-Wellen-Lücke, darüber die Phase als klassisches Feld. Zwei unabhängige Rechnungen
geben für dieselben Eingaben denselben Wert $c_d=0.30$: eine KT-Renormierung (`code/kt_rg_qp.py`) und ein Monte Carlo der Phasen (`code/dwave_block_mc.py`).

**$c_d$ ist keine Konstante.** Es hängt davon ab, wie groß die Lücke im Verhältnis zur Steifigkeit ist. Kleine Steifigkeit bedeutet, dass die Phase zuerst
aufgibt, bevor die Knoten viel abbauen; dann nähert sich $c_d$ dem s-Wellen-Wert. Mit der gemessenen Lücke von Hg1201 (39 meV):

| $\rho_s(0)/t$ | entspricht | $c_d$ | $T_c=c_d\,\rho_s t$ |
|---|---|---|---|
| 0.12 | Hg-Parameter, homogen | 0.28 | ~180 K |
| 0.061 | Xu-Punkt, homogen gepaart | 0.41 | ~130 K |
| 0.042 | gemessen, optimale Dotierung | 0.48 | ~107 K (gemessen 97 K) |
| 0.036 | gemessen, unterdotiert | 0.51 | ~100 K (gemessen 74 K) |
| 0.021 | Xu-Punkt, Streifen mit Paarung | 0.61 | ~70 K |

Die beiden Zeilen mit gemessener Steifigkeit sind die Kontrolle: Das Modell überschätzt $T_c$ um 10–30 %. Experimentell ist $T_c/\rho_s(0)\approx0.38$–$0.43$.

**Faustregel:** Für Abschätzungen zur d-Welle $c_d=0.3$–$0.6$ verwenden, je nach Steifigkeit, nie 0.9. Und wo es geht, die berechnete Steifigkeit direkt mit der gemessenen
vergleichen. Dann braucht man $c$ gar nicht.

---

## 9. Was in die Kette eingeht, und was offen ist

- **Eingegangen:** $c=0.90(5)$ für voll gegappte Paarung, geprüft an zwei Dichten. Dazu die Steifigkeiten, an denen NQS geeicht wurde (8×8: DQMC 0.135(2) und
  0.157(4), NQS 0.137(6) und 0.163(5)).
- **Eingegangen, aber modellabhängig:** $c_d$ aus dem effektiven Modell. Es setzt voraus, dass die Lücke bis $T_c$ bestehen bleibt, dass die Elektronen mit voller Ladung
  zum Strom beitragen, und es kennt keine Streifen.
- **Offen:** $c_d$ für einen gestreiften Zustand; die Lücke zum jeweiligen Zustand statt eines festen gemessenen Werts; $c$ bei anderem $U$. Für s-Welle fehlen nur größere Gitter,
  die nichts Grundsätzliches ändern dürften.

---

## Anhang: Dateien

| Datei | Zweck |
|---|---|
| `code/jl/run_ahm.jl` | DQMC-Programm (SmoQyDQMC), attraktives Modell, mit Dichteregelung |
| `code/smoqy_read.py` | liest die Ausgaben, legt alle Konventionen fest, Stabilitätsprüfung |
| `code/tut_dqmc_runs.sh`, `tut_dqmc_compare.py` | Beispiel aus Abschnitt 4 |
| `code/stage1_*`, `stage2*`, `stage3*` | Startskripte und Auswertungen der Produktion |
| `code/kt_rg_qp.py`, `dwave_block_mc.py` | effektives d-Wellen-Modell |
| `code/fig_wirbel.py` | Abbildung der Wirbel (Abschnitt 3) |
| `code/fig_dqmc.py` | Abbildungen dieses Tutorials; die gezeichneten Zahlen liegen in `code/ref/` |

Umgebung: `code/jl/Project.toml` und `Manifest.toml` (Julia). Ausführliches Protokoll aller Stufen: [literatur_und_plan.md](literatur_und_plan.md), Abschnitt 4.

## Quellen

Vollständige Angaben mit DOI: [literatur.md](literatur.md).

- Paiva et al. 2004; Fontenele et al. 2022; He et al. 2026: $T_c$ des attraktiven Modells (Angaben und Zahlen in [literatur_und_plan.md](literatur_und_plan.md)).
- Lücke von Hg1201: Vishik et al., PRB 89, 195141 (2014).
- Software: SmoQyDQMC.jl.
