# Neuronale Quantenzustände (NQS) für das Hubbard-Modell: Anwendung im Projekt

Teil der Kette „Struktur → $T_c$“ ([weg_hg1201_tc.md](weg_hg1201_tc.md)) und Geschwister des VAFQMC-Tutorials
([tutorial_vafqmc.md](tutorial_vafqmc.md)). Was offene und geschlossene Schalen sind, erklärt
[tutorial_schaleneffekt.md](tutorial_schaleneffekt.md). Hier geht es um die Methode und ihre Anwendung; die Optionen beschreibt
`code/nqs_sbp.py --help`. Stand 22.12.2026.
Begriffe und Abkürzungen erklärt [grundbegriffe.md](grundbegriffe.md).

---

## 1. Wozu NQS in der Kette

Die Kette braucht den Grundzustand eines Hubbard-Modells auf einem endlichen Gitter und daraus Energie, Paarkorrelationen und
Steifigkeit. Ein NQS beschreibt die Wellenfunktion durch ein neuronales Netz und optimiert sie variationell.

Zwei Eigenschaften machen das für uns interessant:

- **Kein Vorzeichenproblem.** Das Netz liefert für jede Elektronenanordnung $x$ gleich die fertige Amplitude $\psi(x)$. Gesampelt wird nach
  $|\psi(x)|^2$, und das ist nie negativ. VAFQMC kennt die Amplitude dagegen nur als Summe über Hilfsfelder, deren Beiträge verschiedene
  Vorzeichen haben und sich teilweise aufheben. Paarung und Twist verstärken das: Dort bleibt für gepaarte Zustände nur ein mittleres
  Vorzeichen von etwa 0.15 (ausgegeben werden 0.04–0.08, siehe [tutorial_vafqmc.md](tutorial_vafqmc.md), Abschnitt 2.6), beim NQS verschlechtern sie die Statistik nicht.
- **Wenige Vorgaben.** Das Netz kann Korrelationen lernen, die niemand vorher eingebaut hat.

Der Preis: Zehntausende Parameter, teures Training, und man sieht dem Zustand nicht an, was fehlt. Vor allem hat unser NQS auf den dotierten
Clustern ab 8×6 bei $U=8$ mit vergleichbarem Aufwand nie die Energie von VAFQMC erreicht (Abschnitt 9).

**Faustregel im Projekt:** VAFQMC zuerst. Das NQS dient als unabhängige zweite Methode, zum Beispiel für die Steifigkeit, und auf kleinen
Clustern mit exaktem Vergleich.

---

## 2. NQS von Grund auf

### 2.1 Die Wellenfunktion als Funktion

Eine Konfiguration $x$ sagt, welche Plätze mit Spin auf und welche mit Spin ab besetzt sind. Der Zustand ist eine Liste komplexer Zahlen,
eine pro Konfiguration: $|\Psi\rangle=\sum_x\psi(x)|x\rangle$. Auf 4×4 mit 5+5 Elektronen sind das 19 Millionen, auf 16×8 mit 54+54 rund
$10^{73}$. Speichern geht dann nicht mehr. Ein NQS ersetzt die Liste durch eine Funktion $\psi_\theta(x)$ mit einigen Tausend bis
Zehntausend Parametern $\theta$, die man für jedes $x$ einzeln ausrechnen kann.

### 2.2 Erwartungswerte durch Monte Carlo

Die Energie lässt sich als Mittelwert über Konfigurationen schreiben, die mit Wahrscheinlichkeit $|\psi(x)|^2$ gezogen werden:

$$E=\big\langle E_{\rm loc}(x)\big\rangle,\qquad E_{\rm loc}(x)=\sum_{x'}H_{xx'}\frac{\psi(x')}{\psi(x)} .$$

Die Summe läuft nur über Konfigurationen $x'$, die ein einzelner Hüpfer erreicht. Gezogen wird mit dem Metropolis-Verfahren: Ein Elektron
hüpft versuchsweise auf einen Nachbarplatz, angenommen wird mit Wahrscheinlichkeit $\min(1,|\psi(x')/\psi(x)|^2)$. Es kommt nur auf
Verhältnisse an, die Norm wird nie gebraucht.

Die Energie ist **variationell**: Ihr Erwartungswert liegt nie unter der wahren Grundzustandsenergie. Von zwei Zuständen desselben Systems ist
in der Energie also der tiefere der bessere.

### 2.3 Die Varianz als Gütemaß

Wäre $\psi$ ein exakter Eigenzustand, hätte $E_{\rm loc}(x)$ für jedes $x$ denselben Wert. Die Varianz von $E_{\rm loc}$ misst also, wie weit
man von einem Eigenzustand entfernt ist, und zwar ohne Referenzwert. Zwei Vorbehalte:

- Null heißt „Eigenzustand“, nicht „Grundzustand“.
- Zwischen verschiedenen Ansätzen gibt die kleinere Varianz nicht immer die tiefere Energie. Auf 10×10 hatte unser Zustand ohne Paarung die
  kleinere Varianz (7.6 gegen 10.4) und trotzdem die höhere Energie.

### 2.4 Zwei Plätze, alles von Hand

An zwei Plätzen mit je einem Elektron pro Spin lässt sich das alles nachrechnen ($U=8$, Energien in $t$). Es gibt vier Konfigurationen:
zwei, in denen die Elektronen getrennt sitzen, und zwei, in denen beide auf demselben Platz sind. Unsere „Netz“-Funktion hat hier einen
einzigen Parameter $g$:

$$\psi(\text{getrennt})=1,\qquad \psi(\text{zusammen})=g .$$

Aus jeder Konfiguration führen zwei Hüpfer (einer pro Elektron) in die jeweils andere Sorte. Die Formel für die lokale Energie ergibt damit

$$E_{\rm loc}(\text{getrennt})=-2\,\frac{g}{1}=-2g,\qquad E_{\rm loc}(\text{zusammen})=U-2\,\frac{1}{g} .$$

Der Mittelwert mit den Gewichten $1$ und $g^2$ ist die Energie:

| $g$ | $E_{\rm loc}$ getrennt | $E_{\rm loc}$ zusammen | Anteil „zusammen“ | Energie | Varianz |
|---|---|---|---|---|---|
| 1 (unabhängige Elektronen) | −2 | +6 | 50 % | +2.000 | 16 |
| 0.5 | −1 | +4 | 20 % | 0.000 | 4 |
| **0.236** | **−0.472** | **−0.472** | 5.3 % | **−0.472** | **0** |
| 0.1 | −0.2 | −12 | 1 % | −0.317 | 1.4 |

Bei $g=0.236$ sind beide lokalen Energien gleich. Die Varianz ist null, und das ist der exakte Grundzustand. Ist $g$ zu groß, sitzen die
Elektronen zu oft zusammen und zahlen $U$. Ist $g$ zu klein, verschenken sie Bewegungsenergie.

![Zwei Plätze](fig/nqs_zweiplatz.png)

*Links: die beiden lokalen Energien; sie schneiden sich beim Grundzustand. Rechts: die Energie als Funktion des einen Parameters. Punkte: ein
Training ab $g=1$, Energien aus je 4000 Metropolis-Schritten.*

Das Training kennt die Kurve nicht. Es schätzt aus den gezogenen Konfigurationen Energie und Steigung und geht jeweils ein Stück bergab:
$g=1.00\to0.52\to0.36\to0.29\to0.26\to0.25\to\dots\to0.236$.

Beim echten NQS ist nur der Umfang anders: Statt vier sind es viele Millionen Konfigurationen oder mehr, statt eines Parameters $g$
Tausende, und die Varianz erreicht die Null nicht mehr ganz. Zum Nachrechnen (wenige Sekunden, nur numpy und scipy): `python code/tut_klein.py`.

### 2.5 Training: MinSR

*Wer die Methode nur anwenden will, kann diesen Abschnitt überspringen.*

Der einfache Gradientenabstieg behandelt alle Parameter gleich, obwohl manche den Zustand stark ändern und andere kaum. Die **stochastische
Rekonfiguration** (SR) misst Schritte daran, wie stark sich der *Zustand* ändert. Dafür löst man in jedem Schritt ein lineares
Gleichungssystem, dessen Matrix so groß ist wie die Zahl der Parameter $P$, bei uns bis 43 000.

**MinSR** nutzt, dass man viel weniger Stichproben $N_s$ als Parameter hat. Dann lässt sich derselbe Schritt aus einer Matrix berechnen, die nur so
groß ist wie die Stichprobe:

$$\delta\theta=-\eta\,X^\dagger\,(XX^\dagger+\epsilon)^{-1}\,\bar\varepsilon .$$

$X$ enthält für jede Stichprobe die Ableitungen von $\log\psi$ nach den Parametern, $\bar\varepsilon$ die Abweichung der lokalen Energie vom Mittel, $\eta$ ist
die Lernrate und $\epsilon$ ein kleiner Zusatz, der die Inversion stabil hält. Die Kosten wachsen etwa mit $N_s^2$ und nur linear mit $P$.

---

## 3. Unser Ansatz: Paardeterminante mit Transformer-Backflow

Der Ansatz „SBP“ (symmetric backflow pairing) folgt Rende, Viteritti und Georges (arXiv:2608.12465). Unser Code ist aus dem Papiertext
nachgebaut; wo dort Einzelheiten fehlen, haben wir selbst gewählt.

![Schema des SBP-Ansatzes](fig/nqs_schema.png)

*Von der Konfiguration zur Amplitude. Blau: der Teil, der auch ohne Netz da ist. Violett: was das Netz beiträgt.*

$$\psi(x)=\det\big[f_{ij}(x)\big]_{i\in\text{besetzt}\uparrow,\ j\in\text{besetzt}\downarrow},\qquad
f_{ij}(x)=f_0(i-j)+e^{-\lambda|i-j|}\sum_a W_{i-j,a}\;y^{\uparrow}_{ia}(x)\,y^{\downarrow}_{ja}(x)$$

- **$f_0(i-j)$ ist eine feste Paarfunktion**: die Amplitude dafür, dass ein Elektron mit Spin auf an $i$ mit einem mit Spin ab an $j$ ein Paar bildet. Allein
  wäre das ein BCS-Zustand mit fester Teilchenzahl. Freie Fermionen sind darin als Spezialfall enthalten.
- **Der Backflow** macht $f$ davon abhängig, wo *alle anderen* Elektronen sitzen. Man kann es sich wie einen vollen Raum vorstellen: Welchen Weg jemand
  nimmt, hängt davon ab, wo die anderen gerade stehen. So kommen die starken Korrelationen hinein, etwa dass
  Doppelbesetzung bei großem $U$ vermieden wird. Im Beispiel mit zwei Plätzen leistet das der Parameter $g$.
- **Der Transformer** liefert dafür die Merkmale $y$. Das ist dieselbe Art Netz wie in Sprachmodellen. Dort gewichtet es, welche Wörter
  eines Satzes füreinander wichtig sind; hier sind die „Wörter“ (Token) die Gitterplätze, je einer pro Platz und Spin. Jede Schicht lässt die Token
  Information austauschen, mehrere Schichten erfassen auch Zusammenhänge über Dritte. Der Einfluss zwischen zwei Token hängt nur von ihrem Abstand
  ab. Damit ist der Zustand translationsinvariant.
- **Komplexer Backflow** (`--cy`) ist nötig, sobald ein Twist anliegt. Ohne ihn kann sich der Zustand dem Twist nicht anpassen.

**Größe:** Produktion mit $d=32$, 4 Schichten, 4 Köpfen, das sind 36 000 (12×6) bzw. 43 000 (16×8) Parameter. Das Beispiel unten kommt mit 4500 aus.

**Folgen der Bauart, die man kennen muss:**

| Eigenschaft | Folge |
|---|---|
| translationsinvariant | Streifen erscheinen nicht in der Dichte, höchstens in den Strukturfaktoren $N(q)$, $S(q)$ |
| Paarteil eingebaut | Paarung ist leicht darzustellen und wird womöglich begünstigt |
| Spin- und Punktgruppensymmetrie nicht eingebaut | das Training kann im falschen Sektor landen; `--spinproj` und `--mdproj` projizieren |

### Die Gegenprobe ohne Paarung: `--slater`

Um den Verdacht auf eingebaute Paarung zu prüfen, gibt es denselben Transformer mit zwei getrennten Determinanten, je eine für jeden Spin,
aus ebenen Wellen mit Backflow. Er hat keinen Paarteil. Vergleicht man beide auf demselben Cluster mit gleichem Training, sieht man, was am
Paarteil hängt (Abschnitt 6).

---

## 4. Ein Beispiel zum Nachrechnen: 4×4 mit 5+5 Elektronen

$U=8$, $t'=0$, periodische Ränder. Der Fall ist klein genug für exakte Diagonalisierung (ED) und hat eine geschlossene Schale. Alles läuft auf der CPU; die
vier Läufe stehen in `code/runs/i9/run_tut44.sh`.

**Schritt 1: Grundzustand trainieren.**

```bash
python code/nqs_sbp.py 4 4 5 5 8 0 ex_A0 --d 16 --layers 2 --heads 2 --cy \
       --ns 2048 --chains 1024 --iters 600 --decay 200 --neval 65536 --current --eloc
```

Die Zahlen am Anfang sind $L_x$, $L_y$, $N_\uparrow$, $N_\downarrow$, $U$, Twist $A$, danach der Name des Laufs. `--decay 200` senkt die Lernrate über die
letzten 200 Schritte auf ein Zehntel. Am Ende wird der Zustand mit 65 536 frischen Stichproben ausgewertet. **Nur diese Auswertung zählt**,
nie der tiefste Wert im Training: Der ist ein Ausreißer des Rauschens.

Es entstehen `ex_A0.json` (Ergebnisse), `ex_A0.mpack` (Parameter, Eingabe für `--init`) und `ex_A0.ckpt` (Zwischenstand für `--resume`).

**Schritt 2: Gegenprobe ohne Paarteil.** Dieselbe Zeile mit `--slater` statt `--current --eloc`.

**Schritt 3: Twist anlegen**, vom fertigen Zustand aus (wer Schritt 1 überspringen will, nimmt `--init code/ref/params/ex_A0.mpack`):

```bash
python code/nqs_sbp.py 4 4 5 5 8 0.1 ex_A0.1 --d 16 --layers 2 --heads 2 --cy \
       --ns 2048 --chains 1024 --init ex_A0.mpack --iters 300 --decay 150 --neval 65536 --current
```

**Ergebnis:**

| Lauf | Energie NQS | exakt (ED) | Abstand | Varianz | $\rho$ aus dem Strom | $\rho$ aus $\Delta E$ | $\rho$ exakt |
|---|---|---|---|---|---|---|---|
| `ex_A0` | −17.4936(14) | −17.5104 | 0.017 | 0.14 | – | – | – |
| `ex_slater` (ohne Paarteil) | −17.4887(13) | −17.5104 | 0.022 | 0.11 | – | – | – |
| `ex_A0.1` ($A=0.1$) | −17.4461(30) | −17.4672 | 0.021 | 0.58 | 0.141(1) | 0.148(10) | 0.134 |
| `ex_A0.2` ($A=0.2$) | −17.3136(19) | −17.3403 | 0.027 | 0.22 | 0.138(1) | 0.141(2) | 0.130 |

(„$\rho$ exakt“ ist die Steigung der ED-Kurve am jeweiligen $A$, also der Vergleichswert zum Strom. Der leichte Abfall mit $A$ ist echt: Die Energie ist
nicht ganz quadratisch.)

![Beispiel 4×4](fig/nqs_beispiel44.png)

*Links: Energie im Training (gemittelt über die Stichprobe des jeweiligen Schritts). Einzelne Schritte liegen durch Rauschen unter dem exakten Wert,
deshalb zählt nur die Endauswertung. Rechts: Energie gegen Twist. Die grünen Striche sind keine
Fits, sondern die am selben Zustand gemessene Steigung.*

**Was man daran sieht:**

- **Die Energie** liegt 0.1 % über dem exakten Wert, schon mit dem kleinen Netz. Mit $d=32$ und 4 Schichten sind es 0.07 % (−17.498).
- **Der Strom ist der bessere Schätzer.** Bei $A=0.1$ ist sein statistischer Fehler siebenmal kleiner als der aus der Energiedifferenz.
- **Die Steifigkeit liegt 5–6 % zu hoch**, weit außerhalb des statistischen Fehlers. Das ist der Fehler des Ansatzes. Er taucht im Fehlerbalken nicht
  auf; nur der Vergleich mit einem exakten Wert zeigt ihn.
- **Mit und ohne Paarteil** ist die Energie fast gleich, der Unterschied beträgt 0.0003 $t$ pro Platz. Auf 4×4 lässt sich über Paarung also nichts entscheiden.
- **Die Varianz führt in die Irre:** Der Zustand ohne Paarteil hat die kleinere Varianz und trotzdem die höhere Energie.

Zeitaufwand auf dem i9 mit je zwei Läufen gleichzeitig: gut 35 Minuten für den Grundzustand, je 20 für die übrigen.

---

## 5. Steifigkeit: Twist und Strom

Ein Twist $A$ gibt jedem Hüpfer in $x$-Richtung die Phase $e^{iA}$. Die Energie steigt quadratisch, und die Krümmung ist die Steifigkeit:

$$E(A)-E(0)=2N\rho A^2 .$$

Zwei Wege führen zu $\rho$:

1. **Energiedifferenz.** Man braucht zwei getrennt trainierte Zustände. Ihre Trainingsfehler heben sich nicht auf. Auf 16×8 gab das $\rho_x=0.077$
   statt 0.101.
2. **Strom.** Nach Hellmann–Feynman ist $dE/dA=\langle\partial H/\partial A\rangle=\langle J\rangle$, also $\rho=\langle J\rangle/(4NA)$ aus *einem* Zustand (`--current`).
   Voraussetzung ist, dass der Zustand gut optimiert ist. **Das ist unsere Standardmethode.**

Der Twist muss klein genug sein, dass kein anderes Energieniveau zum tiefsten wird. Das prüft man mit mehreren $A$: Auf 16×8 war $\rho_x=0.101$ für
$A=0.025$, $0.05$ und $0.075$ gleich.

**Was dieses $\rho$ ist:** ein **Drude-Gewicht**, also eine obere Schranke für die superfluide Steifigkeit $\rho_s$. Auch ein ideales Metall hat eines. Die
Unterscheidung über die transversale Antwort geht mit diesem Ansatz nicht; mit VAFQMC geht sie ([ergebnisse_xu_punkt.md](ergebnisse_xu_punkt.md)). Einzelheiten zur Messung und zu
den Schaleneffekten: [tutorial_steifigkeit.md](tutorial_steifigkeit.md).

---

## 6. Messgrößen und was sie aussagen

| Größe | Option | Aussage | Vorsicht |
|---|---|---|---|
| Energie | immer | variationelle obere Schranke | nur bei gleichem Cluster, Rand und Füllung vergleichen |
| Varianz | immer | Abstand zu einem Eigenzustand | nicht zwischen Ansatztypen als Rangfolge nehmen |
| Strom | `--current` | Drude-Gewicht (Abschnitt 5) | nicht $\rho_s$ |
| Paarkorrelation $P_d(r)$ | `--pair n` | Plateau bei großem $r$ deutet auf langreichweitige Paarung | siehe unten |
| $N(q)$, $S(q)$ | `--eloc` | Streifen als Maximum bei $q\ne0$ bzw. neben $(\pi,\pi)$ | Dichte selbst ist immer gleichmäßig |
| Symmetrien | `--symdump` | Spin- und Spiegelsektor (`nqs_sym_ana.py`) | auf offenen Schalen immer prüfen |

**Ein Paarplateau allein beweist keine Supraleitung.** Unsere eigenen Daten zeigen, warum:

- Der Ansatz *mit* Paarteil findet auch bei $t'=0$ auf 12×6 ein Plateau (≈ 0.005). Die Literatur sieht dort Streifen ohne Supraleitung.
- Der Ansatz *ohne* Paarteil hat auf 12×12 (Hg-Parameter) kein Plateau: 0.0005(3), gegen etwa 0.0055 mit Paarteil. Der Schätzer ist also in Ordnung, das Plateau kommt aus dem
  Zustand.
- Der gepaarte Zustand liegt tiefer, auf 12×12 um etwa 0.01 $t$ pro Platz. Das ist aber 10- bis 50-mal mehr als eine plausible
  Kondensationsenergie. Der Abstand misst wahrscheinlich vor allem, wie ausdrucksstark die beiden Ansätze sind.
- Die Steifigkeit ist mit und ohne Paarteil gleich: auf 12×6 (periodisch, 31+31) 0.146(3) gegen 0.145(4). Sie hängt also nicht an der Paarung, wie man es von einem
  Drude-Gewicht erwartet.

---

## 7. Prüfungen gegen bekannte Werte

| System | Größe | NQS | Referenz |
|---|---|---|---|
| 4×4, 5+5, $U=8$ | $E$ | −17.498(1) | ED −17.5104 |
| 4×4, 5+5, $U=8$ | $\rho$ | 0.142 | ED 0.133 |
| 4×4, 8+8, $U=8$ (Mott-Isolator) | $\rho$ | −0.017(4) | ED −0.019 |
| 4×4, 4+4, $U=-4$ | $E$ | −26.9180 | ED −26.9195 |
| 8×8, 28+28, $U=-4$ | $E$ | −166.395 | AFQMC −166.479(5) |
| 8×8, 28+28, $U=-4$ | $\rho$ | 0.163(5) | DQMC 0.157(4) |
| 8×4, 14+14, $U=8$ | $E$ | −24.415(4) | HFDS-NQS −24.426(2) (varbench) |
| 4×4, 7+7, $U=8$ (offene Schale) | $E$ | −11.53, mit Projektion −11.66 | ED −11.87 |

Der Mott-Isolator ist die schärfste Probe für $\rho$: Der Zustand muss dort die Steifigkeit fast ganz auslöschen, und er tut es. Die letzte Zeile zeigt die
Grenze, um die es jetzt geht.

---

## 8. Grenzen und Fallstricke

**Regel für die Clusterwahl:** Verlässlich ist der Ansatz, wenn die freien Fermionen eine geschlossene Schale haben. Prüfen mit
`code/shell_check.py`. Bei offenen Schalen mit mehreren Paaren ist der Grundzustand kein Produkt gleicher Paare mehr, und das Training
landet leicht im falschen Symmetriesektor. Gründe und Zahlen: [ansatz_grenzen.md](ansatz_grenzen.md).

| Symptom | Ursache | Abhilfe |
|---|---|---|
| Steifigkeit genau an der oberen Schranke, Zustand „eingefroren“ | reeller Backflow im Twist | `--cy` |
| $\rho$ aus Energiedifferenzen springt | Trainingsversatz zwischen den Zuständen | Strom messen (`--current`) |
| Energie bleibt 3 % über der ED | offene Schale oder falscher Spinsektor | anderer Cluster, `--spinproj`, `--symdump` |
| NaN im Training | Parameter oder MinSR-Matrix in float32 | Parameter und SR immer float64 (Standard), `--shift` erhöhen |
| Speicherfehler, oft als `No valid config found!` getarnt | Ableitungsmatrix oder Endauswertung zu groß | `--chunk`, `--chunkbwd`, `--evalpart` kleiner; JAX mehr Speicher geben ([betrieb.md](betrieb.md)) |
| Zustand vom kleinen Gitter ist auf dem großen direkt unbrauchbar | die Paarfunktion $f_0$ passt nicht | nur als Startpunkt nehmen und voll nachtrainieren (`transfer_full.py`) |
| Energie fällt am Ende noch deutlich | nicht auskonvergiert | mehr Schritte, dann `--decay` |

**Rechenzeit:** 16×8 brauchte 269 s pro Schritt auf der GTX 1070 Ti und 28 s auf einer gemieteten RTX 5090, bei einigen Hundert Schritten.

---

## 9. Vergleich mit VAFQMC auf denselben Clustern

| Cluster ($U=8$) | NQS (SBP) | VAFQMC | tiefer |
|---|---|---|---|
| 4×4, 5+5, $t'=0$ | −17.498(1) | −17.489(13) | gleich (ED −17.510) |
| 4×8, 14+14, $t'=0$ | **−24.415(4)** | −24.269(7) | NQS |
| 8×6, 20+20, Hg | −41.342(9) | **−41.578(18)** | VAFQMC, 0.6 % |
| 12×6, 30+30, Hg | −61.604(8) | **−62.066(23)** | VAFQMC, 0.7 % |
| 16×8, 54+54, Hg | −107.433(12) | **−107.569(47)** | VAFQMC, 0.1 % |
| 16×16, 112+112, $t'=0$ | −192.072(23) | **−194.056(24)** (Streifen) | VAFQMC, 1.0 % |

Bemerkenswert ist das, weil VAFQMC mit einem bis einigen Dutzend Parametern gegen Zehntausende gewinnt. Auf 16×16 ist der Grund bekannt: Der tiefere
Zustand hat Streifen, und die stellt unser translationsinvarianter Ansatz schlecht dar.

Entscheidend ist die Größenordnung: Pro Platz liegt das NQS auf den vier größeren Clustern um 0.001–0.008 $t$ zu hoch. Am Xu-Punkt auf 12×12 liegen gepaarter
und ungepaarter Zustand 0.0026(7) $t$ auseinander. Der Rückstand ist also meist so groß wie der Effekt, über den man entscheiden möchte. Auch der Aufwand
spricht für VAFQMC: 16×8 kostete dort 13 s pro Schritt auf einer RTX 3090, das NQS 28 s auf einer RTX 5090.

**Das ist kein Urteil über NQS allgemein.** Der Vergleich mit der Literatur geht in beide Richtungen:

- Am Punkt von Roth et al. ($U=4$, 12×12) liegt unser VAFQMC mit $E/N=-1.0781(2)$ unter deren NQS (−1.0751(1)).
- Am Punkt von Rende et al. ($U=8$, $t'=-0.2$, 12×12) liegt deren NQS mit −0.74425(1) klar unter unserem ungepaarten VAFQMC-Zustand (−0.7379(11), gleiche Ränder); noch tiefer liegt ein neuronales Tensornetz (−0.74583(2), Chen et al. 2026). Es
  ist derselbe Ansatztyp wie unserer, aber mit Symmetrieprojektion, viel längerem Training und viel mehr Rechenzeit (rund 7000 Stunden auf H200-Karten für die ganze Arbeit).

Bei den lokalen Steifigkeiten stimmen beide Methoden auf 10 % überein, solange der Zustand derselbe ist: 12×6 (antiperiodisch, 30+30) 0.121(3) gegen 0.111(1), 16×8 0.101(2)
gegen 0.110(1). Auf 8×6 weicht VAFQMC mit antiferromagnetischer Ordnung stärker ab (0.079 gegen 0.103).

**Ein Beweis ist diese Übereinstimmung nicht.** Auf 4×4 bei Dotierung 1/8 liegen beide Methoden gemeinsam daneben: mit den Hüpftermen des Xu-Punkts am periodischen Rand beide um rund 50 % über dem exakten Wert, mit denen von Hg1201 nur um 3–4 %
([tutorial_steifigkeit.md](tutorial_steifigkeit.md), Abschnitt 11).

---

## 10. Was in die Kette eingeht, und was offen ist

- **Eingegangen:** $\rho\approx0.10$–$0.15$ für Hg-Parameter auf 12×6 und 16×8, je nach Richtung und Rand, von VAFQMC auf 10 % ebenso gefunden. Gegen ED stimmt der Wert auf einigen 4×4-Systemen auf 5 %, auf anderen liegt er bis zu 50 % zu hoch (Abschnitt 9).
- **Umgedeutet:** Das ist ein Drude-Gewicht. Als $\rho_s$ gelesen ergäbe es ein $T_c$ weit über dem Experiment. Wie die Steifigkeit in den richtigen Bereich
  kommen kann, vor allem durch Streifen, zeigt [ergebnisse_xu_punkt.md](ergebnisse_xu_punkt.md).
- **Offen:** Ob das NQS bei großen *gepaarten* Zellen einen Platz hat, wo VAFQMC am Vorzeichen scheitert. Dafür spricht nur, dass es kein
  Vorzeichenproblem kennt. Dagegen spricht bisher alles Gemessene: Es erreicht mit vergleichbarem Aufwand die Energien nicht, und Streifen kann es
  kaum darstellen. Rende et al. zeigen, dass der Ansatztyp sehr gut werden kann, aber mit einem Aufwand weit jenseits unserer Mittel.

---

## Anhang: Dateien

| Datei | Zweck |
|---|---|
| `code/nqs_sbp.py` | Hauptprogramm: Training, Twist, alle Messgrößen |
| `code/nqs_sbp_qp.py` | Quasiteilchen ($N_\uparrow=N_\downarrow+1$), Schutz gegen NaN |
| `code/nqs_sbp_loc.py`, `nqs_sbp_joint.py`, `transfer_*.py` | Versuche mit größenunabhängigen Parametern (nicht in Produktion) |
| `code/nqs_sym_ana.py`, `shell_check.py`, `struct_fac.py` | Symmetrien, Schalen, Strukturfaktoren |
| `code/tut_klein.py` | Beispiel mit zwei Plätzen (Abschnitt 2.4) |
| `code/fig_nqs.py`, `code/runs/i9/run_tut44.sh` | Abbildungen und Beispiel dieses Tutorials; Zahlen in `code/ref/nqs_4x4.json`, trainierter Zustand in `code/ref/params/` |

Alle Läufe: [laeufe_index.md](laeufe_index.md), Namen: [laeufe_namen.md](laeufe_namen.md), Rechner: [betrieb.md](betrieb.md), Umgebung: `code/environment.yml`.

## Quellen

Vollständige Angaben mit DOI: [literatur.md](literatur.md).

- Ansatz: Rende, Viteritti, Georges, arXiv:2608.12465.
- Vergleichswerte: Roth et al., arXiv:2511.07566; varbench-Datensatz; ED, DQMC und VAFQMC aus diesem Projekt.
- Software: NetKet, JAX.
