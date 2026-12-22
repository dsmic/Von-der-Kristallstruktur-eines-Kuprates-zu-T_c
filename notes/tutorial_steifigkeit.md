# Steifigkeit: was sie ist, wie man sie misst und wann sie superfluid ist

Der zentrale Begriff der Kette „Struktur → $T_c$“ ([weg_hg1201_tc.md](weg_hg1201_tc.md)). Dieses Tutorial erklärt den Begriff und die Messung für alle Methoden gemeinsam. Die Methoden selbst: [tutorial_vafqmc.md](tutorial_vafqmc.md),
[tutorial_nqs.md](tutorial_nqs.md), [tutorial_dqmc.md](tutorial_dqmc.md). Es ersetzt das frühere Tutorial zur Hg1201-Steifigkeit vom 8.12. (git-Historie, Commit `6d115ed`). Stand 22.12.2026.

---

## 1. Worum es geht

In einem Supraleiter haben alle Cooper-Paare dieselbe Phase. Verdreht man sie von einem Ende zum anderen, kostet das Energie. Die **Steifigkeit** $\rho_s$ sagt, wie viel. Sie bestimmt, bei welcher Temperatur die
Phase durcheinandergerät, und damit $T_c$.

Man kann sie auf zwei Arten kennenlernen:

- **im Experiment** über die Eindringtiefe $\lambda$: Je steifer, desto kürzer dringt ein Magnetfeld ein.
- **in der Rechnung** über die Antwort des Grundzustands auf ein Vektorpotential.

Das klingt einfach. Der Haken: **Die naheliegende Rechnung misst etwas anderes.** Sie liefert das Drude-Gewicht, und das hat auch ein gewöhnliches Metall. Wir haben das selbst lange verwechselt.

---

## 2. Drei Größen, die man leicht verwechselt

Ein Vektorpotential $A$ gibt einem Elektron beim Hüpfen in $x$-Richtung die Phase $e^{iA}$. Die Energie steigt dann quadratisch:

$$E(A)-E(0)=2N\rho A^2 .$$

Je nachdem, *was* man das System tun lässt und *wie* das Feld aussieht, bedeutet $\rho$ etwas Verschiedenes:

| Größe | Feld | der Zustand darf sich anpassen | Metall | Supraleiter | Isolator |
|---|---|---|---|---|---|
| **obere Schranke** (diamagnetisch) | beliebig | nein | > 0 | > 0 | > 0 |
| **Drude-Gewicht** $D$ | gleichförmig | ja | **> 0** | **> 0** | 0 |
| **superfluide Steifigkeit** $\rho_s$ | quer gewellt, sehr lange Welle | ja | **0** | **> 0** | 0 |

**Warum hat ein Metall ein Drude-Gewicht?** In einem idealen Metall ohne Stöße fließt ein einmal angestoßener Strom ewig weiter. Gegen ein gleichförmiges Feld kann es sich also nicht durch Umordnen wehren, genau wie ein Supraleiter.

**Warum unterscheidet das gewellte Feld?** Ein quer gewelltes Vektorpotential enthält ein Magnetfeld. Ein Metall lässt es durch: Die Elektronen ordnen sich so um, dass keine Energie nötig ist. Ein Supraleiter verdrängt es (Meißner-Effekt), und das kostet Energie.

> **Merksatz:** Gleichförmig gemessen sieht man, ob etwas *leitet*. Erst quer gewellt sieht man, ob es *supraleitet*.

**In einem sauberen Supraleiter am absoluten Nullpunkt ist $\rho_s=D$.** Dann ist das gesamte Drude-Gewicht superfluid. Ob das zutrifft, ist aber gerade die Frage, und die gleichförmige Messung kann sie nicht beantworten.

---

## 3. Ein Beispiel in Sekunden

Das Skript rechnet dasselbe Band einmal als Metall und zweimal als d-Wellen-Supraleiter (Mean-Field, Temperatur null):

```bash
python code/tut_steifigkeit.py
```

| | gleichförmig | quer, Wellenlänge 12 | 24 | 48 | 96 | 240 |
|---|---|---|---|---|---|---|
| Metall | **0.193** | −0.009 | −0.002 | −0.001 | −0.001 | **0.000** |
| Supraleiter, kleine Lücke (0.059 $t$) | **0.191** | 0.050 | 0.083 | 0.117 | 0.146 | **0.170** |
| Supraleiter, große Lücke (0.2 $t$) | **0.186** | 0.103 | 0.134 | 0.156 | 0.170 | **0.179** |

Drei Dinge fallen auf:

1. **Gleichförmig sind alle drei fast gleich.** Paarung ändert das Drude-Gewicht kaum. Dass unsere Zustände mit und ohne Paarung ähnliche lokale Steifigkeiten haben, ist also kein Widerspruch. Es ist zu erwarten.
2. **Transversal trennen sie sich eindeutig:** Metall null, Supraleiter nicht. (Das gilt auf großen Gittern wie hier, 960×960; zu kleinen siehe Abschnitt 6.)
3. **Bei kurzer Wellenlänge sieht man nur einen Teil**, und zwar umso weniger, je kleiner die Lücke ist. Das ist der Punkt, an dem man sich beim nächsten Mal irrt.

![Transversale Steifigkeit gegen Wellenlänge](fig/steifigkeit_q.png)

*Links: transversale Steifigkeit gegen die Wellenlänge des Feldes; die gestrichelten Stücke rechts zeigen den gleichförmigen Wert. Rechts: der sichtbare Anteil, dazu DQMC-Werte für einen sicheren Supraleiter ($U=-4$, $T=0.1$) und unser VAFQMC-Wert.*

---

## 4. Warum bei kurzer Welle ein Teil unsichtbar bleibt

Cooper-Paare haben eine Ausdehnung $\xi$. Ändert sich das Feld über diese Länge schon merklich, mitteln die Paare darüber und reagieren schwächer. Eine kleine Lücke bedeutet große Paare, also starke Dämpfung.

Auf einem Gitter der Länge $L$ ist die längste Welle gerade $L$. Bei 12×12 heißt das: Von einem *vollständig* superfluiden Zustand mit der Lücke unseres Xu-Zustands sieht man nur etwa ein Viertel.

**Daraus folgt für die Deutung:**

- Ein kleiner transversaler Wert ist **kein** Beleg dafür, dass nur ein Teil superfluid ist.
- Er ist aber eine **untere Schätzung** für $\rho_s$, und das Drude-Gewicht eine obere. Dazwischen liegt der wahre Wert.
- Um den Anteil wirklich zu bestimmen, braucht man längere Wellen. Statt größerer Flächen helfen auch *gestreckte* Zellen: 24×6 hat so viele Plätze wie 12×12, aber die doppelte Wellenlänge.

---

## 5. Wie man misst: vier Schätzer

| Schätzer | was man tut | liefert | womit |
|---|---|---|---|
| Energiedifferenz | zwei Zustände trainieren, bei $A=0$ und $A\neq0$ | $D$ | beide Methoden; ungenau |
| **Strom** | ein Zustand bei $A\ne0$, $\rho=\langle J\rangle/(4NA)$ | $D$ | NQS: `--current`; VAFQMC: `--A` |
| **lokale Ableitung** | ein Zustand bei $A=0$, $\rho=\tfrac{1}{4N}\,d\langle J\rangle/dA$ bei festen Parametern | $D$ | VAFQMC: `--rho_a` |
| **transversal** | dieselbe Ableitung mit gewelltem Feld | $\rho_T(q)$ | VAFQMC: `--rho_a --rho_q 1`; DQMC: `rho_s` |

- **Die Energiedifferenz ist die schlechteste Wahl.** Zwei getrennt trainierte Zustände haben verschiedene Trainingsfehler. Das gab uns auf 16×8 einmal 0.077 statt 0.101.
- **Der Strom** nutzt $dE/dA=\langle J\rangle$ (Hellmann–Feynman) und braucht nur einen Zustand. Er setzt voraus, dass dieser gut optimiert ist.
- **Die lokale Ableitung** braucht nicht einmal einen Twist. Bei $A=0$ ändern sich die besten Parameter erst in zweiter Ordnung, deshalb darf man sie festhalten.
- **Transversal mit NQS geht nicht:** Unser Ansatz ist translationsinvariant und kann auf ein gewelltes Feld nicht reagieren.

**Obere Schranke zur Kontrolle.** Verbietet man dem Zustand jede Anpassung, bleibt der diamagnetische Term. Jeder Messwert muss darunter liegen. Für Hg-Parameter auf 12×6 ist die Schranke 0.206, gemessen 0.151. Liegt ein Wert *genau* auf der Schranke, ist der Ansatz nicht
in der Lage zu reagieren (Abschnitt 8).

**Das variationelle Risiko.** Für die Energie gilt: Der wahre Wert liegt nie höher. Für die Steifigkeit gilt nichts dergleichen. Ein zu einfacher Zustand reagiert zu wenig und gibt eine zu *große* Steifigkeit. Auf 4×4 liegt unser NQS 5 % über dem exakten Wert.

---

## 6. Endliche Gitter: was sonst noch hineinspielt

**Schalen.** Schon freie Elektronen haben auf kleinen Gittern je nach Form, Rand und Richtung verschiedene Steifigkeiten (Hg-Parameter):

| Gitter | $D$ frei, x | $D$ frei, y |
|---|---|---|
| 12×6, periodisch | 0.306 | 0.232 |
| 16×8, antiperiodisch in y | 0.249 | 0.299 |
| unendlich | 0.257 | 0.257 |

Eine Anisotropie ist also noch kein Zeichen für Streifen.

**Auch die Null des Metalls gilt nur im Großen.** Auf 16×16 mit periodischen Rändern haben *freie* Elektronen bei Hg-Füllung eine transversale Antwort von 41 % ihres Drude-Gewichts, ganz ohne Supraleitung. Unser VAFQMC-Zustand kam dort auf 37–43 %, also auf nichts Besonderes. Ein positiver Wert
auf einem einzelnen kleinen Gitter beweist deshalb nichts. **Immer denselben Cluster ohne Paarung danebenlegen, und über Twists mitteln.** Mehr zu Schalen: [tutorial_schaleneffekt.md](tutorial_schaleneffekt.md).

**Twist-Mittelung.** Man rechnet bei mehreren Randbedingungen und mittelt. Bei einem Supraleiter tragen die Paare an einem Twist zusätzlich Impuls. Man wählt die *Windung* der Paarphase so, dass dieser Impuls möglichst klein ist; ohne ihn sind
nur periodische und antiperiodische Ränder.

**Der Zusatzterm am Twist.** Fließt schon im Grundzustand ein Strom, genügt die Ableitung nach $A$ nicht; ein zweiter Term aus dem Dauerstrom kommt hinzu. VAFQMC rechnet ihn automatisch mit.

**Streifen.** Hier gelten eigene Regeln:

- $\rho$ ist quer und entlang der Streifen verschieden. Je nach Mittelung (arithmetisch oder geometrisch) kommt etwas anderes heraus.
- *Entlang* der Streifen ist die transversale Antwort schon ohne Paarung positiv (16×8: 0.027). Das liegt vermutlich daran, dass die Streifen wie einzelne Ketten leiten.
- Deshalb zählt dort nur der **Unterschied** zwischen gepaartem und ungepaartem Zustand.

---

## 7. Vom Experiment zur Zahl

Aus der Eindringtiefe folgt die Steifigkeit einer einzelnen Kupferoxid-Ebene, mit dem Ebenenabstand $d$ (Hg1201: 9.51 Å):

$$J=\frac{\hbar^2 d}{4\mu_0 e^2\lambda^2}.$$

Das ist dieselbe Größe wie $\rho_s$ in unserer Konvention. Das Beispielskript rechnet es aus:

| Hg1201 | $\lambda$ | $J/t$ | $J$ | $T_c$ |
|---|---|---|---|---|
| nahe Dotierung 1/8 (NMR) | 176 nm | 0.036 | 192 K | 74 K |
| optimal (interpoliert) | 155 nm | 0.046 | 247 K | 97 K |

Zur Umrechnung in $T_c$ gilt am Übergang $\rho_s(T_c)=2T_c/\pi$. Wie weit $\rho_s$ bis dahin gefallen ist, beschreibt der Faktor $c$ ([tutorial_dqmc.md](tutorial_dqmc.md)).

---

## 8. Fallstricke

| Was geschah | Warum | Was hilft |
|---|---|---|
| positive transversale Antwort als Beweis gelesen | Schaleneffekt, auch freie Elektronen zeigen sie | ungepaarten Zustand auf demselben Cluster messen, Twists mitteln |
| Drude-Gewicht als $\rho_s$ gelesen | gleichförmiges Feld | transversal messen, ungepaarten Zustand vergleichen |
| „nur 25 % superfluid“ | kurze Welle (Abschnitt 4) | mit einem sicher supraleitenden Fall vergleichen; längere Zelle |
| $\rho$ genau an der oberen Schranke | Ansatz kann nicht reagieren (reeller Backflow) | NQS mit `--cy` |
| $\rho$ springt oder wird negativ | anderes Niveau wird besetzt | kleineres $A$, geschlossene Schale, Orbitale adiabatisch verfolgen |
| Dauerstrom vergessen | Twist im Grundzustand | Zusatzterm (Abschnitt 6) |
| zu großer Fehler am gepaarten Zustand | kleines Vorzeichen in VAFQMC | `--mu_center`, mehr Stichproben |
| Flussperiode $h/2e$ als Beweis | NQS mit Paarteil zeigt sie auch, wo keine Supraleitung ist | erst an einem bekannten Fall prüfen |
| $E(\theta)$ über große Twists bei d-Welle | der Paarimpuls schließt die Lücke | nur kleine $A$ um einen festen Punkt |

---

## 9. Unsere Ergebnisse

| System | Zustand | $\rho$ gleichförmig | $\rho_T$ transversal |
|---|---|---|---|
| Hg-Parameter, 12×6 | homogen | 0.121(3) NQS, 0.111(1) VAFQMC | – |
| Hg-Parameter, 16×8 x / y | homogen | 0.101(2) / 0.133(2) NQS | – |
| Hg-Parameter, 16×16 | homogen | 0.120 | 0.05, wie beim freien Gas dort |
| Xu-Punkt, 12×12 | homogen, ungepaart | 0.067 | −0.003(1) |
| Xu-Punkt, 12×12 | **homogen, gepaart** | 0.061 | **+0.015(2)** |
| Xu-Punkt, 12×12 | Streifen, ungepaart (quer / entlang) | 0.013 / 0.021 | −0.004(1) / 0.006(1) |
| Xu-Punkt, 12×12 | Streifen, gepaart (quer / entlang) | 0.018 / 0.024 | −0.001(1) / 0.005(1) |
| attraktiv, 8×8, $n=7/8$ | s-Welle | 0.157(4) DQMC, 0.163(5) NQS | |
| Mott-Isolator, 4×4 | halb gefüllt | −0.017(4) NQS, −0.019 exakt | |
| **Hg1201 gemessen** | nahe 1/8 / optimal | **0.036 / 0.046** | |

**Lesart:**

- **Hg-Parameter, homogen:** ein guter Leiter, kein erkennbarer Supraleiter.
- **Xu-Punkt, homogen, gepaart:** Die transversale Antwort hat das richtige Vorzeichen an allen 10 Twists, ohne Paarung an fast keinem. Sichtbar sind 24(3) % von $D$, ein vollständig superfluider Mean-Field-Zustand zeigt unter denselben Bedingungen
  22(1) %. Das passt zu voller Superfluidität, beweist sie aber nicht.
- **Streifen:** Die Paarung ändert die transversale Antwort um höchstens 0.003. Bei der kleineren Lücke dort ist auch nicht viel mehr zu erwarten.

---

## 10. Was in die Kette eingeht, und was offen ist

- **Eingegangen:** die gleichförmige Steifigkeit als obere, die transversale als untere Schätzung für $\rho_s$. In der Kette rechnen wir mit der gleichförmigen, nehmen also $\rho_s=D$ an.
- **Läuft (22.12.):** 24×6 gegen 12×12 am Xu-Punkt. Steigt der sichtbare Anteil von etwa 25 auf 44 %, spricht das für volle Superfluidität. Bleibt er gleich, spricht es dagegen.
- **Offen:** Streifen mit Paarung bei weiteren Twists und längeren Wellen.

---

## Anhang: Dateien

| Datei | Zweck |
|---|---|
| `code/tut_steifigkeit.py`, `fig_steifigkeit.py` | Beispiel und Abbildung |
| `code/bdg_rhoT_q.py`, `bdg_rhoT_protocol.py`, `bdg_rhoT_elongated.py` | Mean-Field: Wellenlänge, unser genaues Protokoll, gestreckte Zellen |
| `code/vafqmc_rho.py`, `vafqmc_par.py --rho_a --rho_q` | Messung in VAFQMC |
| `code/nqs_sbp.py --current` | Strom im NQS |
| `code/smoqy_read.py` (`rho_s0`, `rho_s`) | beide Schätzer in DQMC |
| `code/test_rho*.py` | exakte Tests |

## Quellen

Vollständige Angaben mit DOI: [literatur.md](literatur.md).

- W. Kohn (1964): Drude-Gewicht aus dem Twist. D. J. Scalapino, S. R. White, S. Zhang (1993): Metall, Isolator oder Supraleiter; die Unterscheidung aus Abschnitt 2.
- V. J. Emery, S. A. Kivelson (1995): Phasenschwankungen und $T_c$.
- Eindringtiefen von Hg1201: Mounce et al. (2013), Panagopoulos et al. (1999).
