# Steifigkeit: was sie ist, wie man sie misst und wann sie superfluid ist

Der zentrale Begriff der Kette „Struktur → $T_c$“ ([weg_hg1201_tc.md](weg_hg1201_tc.md)). Dieses Tutorial erklärt den Begriff und die Messung für alle Methoden gemeinsam. Die Methoden selbst: [tutorial_vafqmc.md](tutorial_vafqmc.md),
[tutorial_nqs.md](tutorial_nqs.md), [tutorial_dqmc.md](tutorial_dqmc.md). Es ersetzt das frühere Tutorial zur Hg1201-Steifigkeit vom 8.12. (git-Historie, Commit `6d115ed`). Stand 24.12.2026.
Begriffe und Abkürzungen erklärt [grundbegriffe.md](grundbegriffe.md).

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

**Woher die 2 kommt.** Die Steifigkeit gehört zur Phase $\varphi$ der *Paare*. Verdreht man sie von Platz zu Platz um $\varphi$, kostet das pro Bindung $\tfrac12\rho\varphi^2$, wie bei einer Feder. Ein Paar besteht aus zwei Elektronen und bekommt die doppelte Phase, $\varphi=2A$. Das ergibt
$\tfrac12\rho\,(2A)^2=2\rho A^2$ pro Platz.

**Ein Beispiel:** Dreht man die Paarphase auf 12×12 einmal ganz herum ($\varphi=2\pi/12$ pro Bindung), kostet das bei $\rho=0.061\,t$ zusammen $144\cdot\tfrac12\cdot0.061\cdot(2\pi/12)^2=1.2\,t$. Auf einem doppelt so großen quadratischen Gitter wäre es genauso viel: weniger Verdrehung pro Bindung, dafür
mehr Bindungen. Das ist eine Besonderheit von zwei Dimensionen.

Je nachdem, *was* man das System tun lässt und *wie* das Feld aussieht, bedeutet $\rho$ etwas Verschiedenes:

| Größe | Feld | der Zustand darf sich anpassen | Metall | Supraleiter | Isolator |
|---|---|---|---|---|---|
| **Einfrier-Schranke** (diamagnetischer Term) | beliebig | nein | > 0 | > 0 | > 0 |
| **Drude-Gewicht** $D$ | gleichförmig | ja | **> 0** | **> 0** | 0 |
| **superfluide Steifigkeit** $\rho_s$ | quer gewellt, sehr lange Welle | ja | **0** | **> 0** | 0 |

![Gleichförmiges und quer gewelltes Vektorpotential, ihr Magnetfeld und was sie messen](fig/steifigkeit_feld.png)

*Oben: Pfeile zeigen das Vektorpotential $A_x$ in jeder Zeile des Gitters, die Farbe und die Kurve daneben das Magnetfeld, das darin steckt. Unten: was ein Metall und ein Supraleiter darauf antworten (Mean-Field aus Abschnitt 3; größte Lücke 0.24 $t$; rechts bei Wellenlänge 240, die Skizze zeigt der Übersicht halber 12).*

Ein überall gleiches $A$ enthält kein Magnetfeld. Es wirkt wie eine Phase, die von Platz zu Platz um denselben Betrag weitergedreht wird und sich deshalb auf dem Ring nicht schließen kann. Ändert sich $A$ dagegen *quer* zu seiner Richtung, entsteht ein Feld $B=-dA_x/dy$, abwechselnd nach oben und nach unten. Ob das Magnetfeld da ist oder nicht, macht den ganzen Unterschied:

**Warum hat ein Metall ein Drude-Gewicht?** In einem idealen Metall ohne Stöße fließt ein einmal angestoßener Strom ewig weiter. Gegen ein gleichförmiges Feld kann es sich also nicht durch Umordnen wehren, genau wie ein Supraleiter.

**Warum unterscheidet das gewellte Feld?** Ein Metall lässt ein Magnetfeld durch: Die Elektronen ordnen sich so um, dass keine Energie nötig ist. Ein Supraleiter verdrängt es (Meißner-Effekt), und das kostet Energie.

> **Merksatz:** Gleichförmig gemessen sieht man, ob etwas *leitet*. Erst quer gewellt sieht man, ob es *supraleitet*.

**In einem sauberen Supraleiter am absoluten Nullpunkt ist $\rho_s=D$.** Dann ist das gesamte Drude-Gewicht superfluid. Ob das zutrifft, ist aber gerade die Frage, und die gleichförmige Messung kann sie nicht beantworten.

**Viele Namen, vier Größen.** In unseren Texten und Programmen heißt dieselbe Größe leider verschieden:

| Größe | auch genannt | im Programm |
|---------------------------|--------------------------------------------------|------------------------------|
| Drude-Gewicht $D$ | gleichförmige oder lokale Steifigkeit, $\rho_a$, Krümmung in $\theta$ | `--rho_a`, `--current`; DQMC: `rho_s0` |
| transversale Steifigkeit $\rho_T(q)$ | transversale Antwort, Meißner-Antwort | `--rho_a --rho_q 1`; DQMC: `rho_s` |
| superfluide Steifigkeit $\rho_s$ | im Experiment $J$ | nie direkt: Grenzwert von $\rho_T$ für lange Wellen |
| Einfrier-Schranke | diamagnetischer Term | – |

---

## 3. Ein Beispiel in Sekunden

Das Skript rechnet dasselbe Band einmal als Metall und zweimal als d-Wellen-Supraleiter (Mean-Field, Temperatur null):

```bash
python code/tut_steifigkeit.py
```

| | gleichförmig | quer, Wellenlänge 12 | 24 | 48 | 96 | 240 |
|---|---|---|---|---|---|---|
| Metall | **0.193** | −0.009 | −0.002 | −0.001 | −0.001 | **0.000** |
| Supraleiter, größte Lücke 0.24 $t$ | **0.191** | 0.050 | 0.083 | 0.117 | 0.146 | **0.170** |
| Supraleiter, größte Lücke 0.8 $t$ | **0.186** | 0.103 | 0.134 | 0.156 | 0.170 | **0.179** |

(Angegeben ist die größte Lücke $\Delta_{\max}$. VAFQMC zählt anders: Sein Parameter $\Delta_0$ ist ein Viertel davon. 0.24 $t$ entspricht unserem homogenen Xu-Zustand mit $\Delta_0=0.059$. Das ist ein Parameter der Wellenfunktion, keine gemessene Anregungslücke;
gemessen sind an Hg1201 0.085 $t$ = 39 meV.)

Drei Dinge fallen auf:

1. **Gleichförmig sind alle drei fast gleich.** Paarung ändert das Drude-Gewicht kaum. Dass unsere Zustände mit und ohne Paarung ähnliche lokale Steifigkeiten haben, ist also kein Widerspruch. Es ist zu erwarten.
2. **Transversal trennen sie sich eindeutig:** Metall null, Supraleiter nicht. Die kleinen negativen Werte des Metalls sind der gewöhnliche Bahnmagnetismus der Elektronen: Hier senkt das Feld die Energie sogar ein wenig (paramagnetisch). Er verschwindet mit wachsender Wellenlänge. (Das gilt auf großen Gittern wie hier, 960×960; zu kleinen siehe Abschnitt 6.)
3. **Bei kurzer Wellenlänge sieht man nur einen Teil**, und zwar umso weniger, je kleiner die Lücke ist. Das ist der Punkt, an dem man sich beim nächsten Mal irrt.

![Transversale Steifigkeit gegen Wellenlänge](fig/steifigkeit_q.png)

*Links: transversale Steifigkeit gegen die Wellenlänge des Feldes; die gestrichelten Stücke rechts zeigen den gleichförmigen Wert. Rechts: der sichtbare Anteil, dazu unser VAFQMC-Wert. Die DQMC-Punkte gehören zu einem anderen Modell (attraktiv, s-Welle, $U=-4$, $T=0.1$), das sicher supraleitet; seine Paare sind kleiner, deshalb sieht man mehr.*

---

## 4. Warum bei kurzer Welle ein Teil unsichtbar bleibt

Cooper-Paare haben eine Ausdehnung $\xi$. Ändert sich das Feld über diese Länge schon merklich, mitteln die Paare darüber und reagieren schwächer. Eine kleine Lücke bedeutet große Paare, also starke Dämpfung.

Eine Faustregel aus der Tabelle: Bei der Lücke unseres Xu-Zustands (0.24 $t$) sieht man die Hälfte erst, wenn die Welle etwa 30 Plätze lang ist.

Auf einem Gitter der Länge $L$ ist die längste Welle gerade $L$. Bei 12×12 heißt das: Von einem *vollständig* superfluiden Zustand mit der Lücke unseres Xu-Zustands sieht man nur etwa ein Viertel.

Genau das messen wir am Xu-Punkt: 24(3) % der lokalen Steifigkeit, gemittelt über 10 Twists. Der vollständig superfluide Mean-Field-Zustand gibt an denselben Twists 22(1) %. Auch im attraktiven Modell, das sicher supraleitet, fehlt ein Teil, dort weniger, weil die Paare kleiner sind:
auf 8×8 sind 71 % sichtbar ([tutorial_dqmc.md](tutorial_dqmc.md), Abschnitt 5).

**Daraus folgt für die Deutung:**

- Ein kleiner transversaler Wert ist **kein** Beleg dafür, dass nur ein Teil superfluid ist.
- Er ist aber eine **untere Schätzung** für $\rho_s$, und das Drude-Gewicht eine obere. Dazwischen liegt der wahre Wert. Das gilt nur, wenn man über Twists mittelt und der ungepaarte Zustand auf demselben Gitter nahe null liegt (Abschnitt 6).
- Um den Anteil wirklich zu bestimmen, braucht man längere Wellen. Statt größerer Flächen helfen auch *gestreckte* Zellen: 24×6 hat so viele Plätze wie 12×12, aber die doppelte Wellenlänge.

**Die Probe mit der längeren Welle.** Wäre nur ein Viertel superfluid, müsste der sichtbare Anteil auf 24×6 ungefähr gleich bleiben. Ist alles superfluid, muss er steigen, im Mean-Field auf 44 %. Gemessen:

| Gitter | Wellenlänge | $\rho_T$ gepaart | sichtbar | Mean-Field, voll superfluid | $\rho_T$ ungepaart |
|---|---|---|---|---|---|
| 12×12 (10 Twists) | 12 | +0.0146(18) | 24(3) % | 22(1) % | −0.003(1) |
| 24×6 (4 Ränder) | 24 | +0.026(2) | 42(3) % | 44 % | −0.001(3) (10 Twists) |
| 24×8 (4 Ränder) | 24 | +0.026(2) | 40(4) % | 44 % | +0.002(2) (5 Twists) |

Der Anteil steigt, und zwar so weit wie bei einem vollständigen Supraleiter mit der Lücke unseres Ansatzes. Die Deutung hatten wir vor der Messung festgelegt: um 44 % passt, um 25 % spricht dagegen, 30–40 % entscheidet nichts. 24×6 passt zu 44 %, 24×8 liegt genau an der Grenze zum unentschiedenen Bereich. Beide liegen weit über 25 % (6σ und 4σ). Die Breite 6 oder 8 macht im Rahmen der Fehler keinen Unterschied.

Zum Messverfahren: Die Werte fassen Rechnungen mit und ohne feste Teilchenzahl zusammen; beide stimmen überein ([tutorial_vafqmc.md](tutorial_vafqmc.md), Abschnitt 7). Auf 24×8 ist ein Block weggelassen, den ein einzelner Ausreißer unbrauchbar gemacht hat. Mit ihm wären es 39(7) %.

**Was die Probe nicht zeigt.** Zwei Einschränkungen sind wichtig:

- *Die 44 % hängen von der angenommenen Lücke ab.* Bei größerer Lücke sind die Paare kleiner, und man sähe von einem vollständigen Supraleiter mehr. Lässt man die Lücke offen, passen superfluide Anteile von 100 % bis hinunter zu etwa der Hälfte gleich gut zu allen drei Gittern. Belegt ist also: mindestens etwa die Hälfte.
- *Ein gepaarter Ansatz muss das Feld verdrängen.* Die Messung zeigt, dass unser Zustand supraleitet. Ob das Hubbard-Modell diesen Zustand bevorzugt, sagt nur die Energie.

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
- **Die lokale Ableitung** braucht nicht einmal einen Twist. Bei $A=0$ ändern sich die besten Parameter erst in zweiter Ordnung, deshalb darf man sie festhalten. An einem Twist gilt das nicht mehr streng; dort ist der Wert eine obere Schranke für $D$.
- **Transversal mit NQS geht nicht:** Unser Ansatz ist translationsinvariant und kann auf ein gewelltes Feld nicht reagieren.

**Die Einfrier-Schranke zur Kontrolle.** Verbietet man dem Zustand jede Anpassung, bleibt der diamagnetische Term. Jeder Messwert muss darunter liegen. Für Hg-Parameter auf 12×6 (periodisch, 31+31) ist die Schranke 0.206, mit dem Strom gemessen 0.146. Liegt ein Wert *genau* auf der Schranke, ist der Ansatz nicht
in der Lage zu reagieren (Abschnitt 8).

**Das variationelle Risiko.** Für die Energie gilt: Der wahre Wert liegt nie höher. Für die Steifigkeit gilt nichts dergleichen. Ein zu einfacher Zustand reagiert zu wenig und gibt eine zu *große* Steifigkeit. Auf 4×4 liegt unser NQS bei 5+5 Elektronen 5 % über dem exakten Wert, bei 7+7 sind es bis zu 50 % (Abschnitt 11).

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

**Twist-Mittelung.** Ein kleines Gitter kennt nur wenige Wellenvektoren. Ein Twist verschiebt sie ([grundbegriffe.md](grundbegriffe.md), Abschnitt 5). Mittelt man über viele Twists, tastet man nach und nach alle ab, als wäre das Gitter größer. Bei einem Supraleiter tragen die Paare an einem Twist zusätzlich Impuls. Man wählt die *Windung* der Paarphase so, dass dieser Impuls möglichst klein ist; ohne ihn sind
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

Das ist dieselbe Größe wie $\rho_s$ in unserer Konvention. Der Schichtaufbau steckt schon darin: $d$ rechnet auf eine Ebene um, und $\lambda$ ist die Tiefe für Ströme *in* der Ebene. Quer dazu ist sie zehn- bis fünfzigmal so groß. Das Beispielskript rechnet es aus:

| Hg1201 | $\lambda$ | $J/t$ | $J$ | $T_c$ |
|---|---|---|---|---|
| unterdotiert, etwa 0.11 (NMR) | 176 nm | 0.036 | 192 K | 74 K |
| optimal (Suszeptibilität; Optik 166 nm, Magnetisierung 162 nm) | 162 nm | 0.042 | 226 K | 97 K |

Zur Umrechnung in $T_c$ gilt am Übergang $\rho_s(T_c)=2T_c/\pi$. Wie weit $\rho_s$ bis dahin gefallen ist, beschreibt der Faktor $c$ ([tutorial_dqmc.md](tutorial_dqmc.md)).

---

## 8. Fallstricke

| Was geschah | Warum | Was hilft |
|---|---|---|
| positive transversale Antwort als Beweis gelesen | Schaleneffekt, auch freie Elektronen zeigen sie | ungepaarten Zustand auf demselben Cluster messen, Twists mitteln |
| Drude-Gewicht als $\rho_s$ gelesen | gleichförmiges Feld | transversal messen, ungepaarten Zustand vergleichen |
| „nur 25 % superfluid“ | kurze Welle (Abschnitt 4) | mit einem sicher supraleitenden Fall vergleichen; längere Zelle |
| $\rho$ genau an der Einfrier-Schranke | Ansatz kann nicht reagieren (reeller Backflow) | NQS mit `--cy` |
| $\rho$ springt oder wird negativ | anderes Niveau wird besetzt | kleineres $A$, geschlossene Schale, Orbitale adiabatisch verfolgen |
| Dauerstrom vergessen | Twist im Grundzustand | Zusatzterm (Abschnitt 6) |
| zu großer Fehler am gepaarten Zustand | kleines Vorzeichen in VAFQMC | `--mu_center`, mehr Stichproben |
| Flussperiode $h/2e$ als Beweis | NQS mit Paarteil zeigt sie auch, wo keine Supraleitung ist | erst an einem bekannten Fall prüfen |
| $E(\theta)$ über große Twists bei d-Welle | der Paarimpuls schließt die Lücke | nur kleine $A$ um einen festen Punkt |

---

## 9. Unsere Ergebnisse

| System | Zustand | $\rho$ gleichförmig | $\rho_T$ transversal |
|---|---|---|---|
| Hg-Parameter, 12×6 (antiperiodisch in x, 30+30) | homogen | 0.121(3) NQS, 0.111(1) VAFQMC | – |
| Hg-Parameter, 16×8 x / y | homogen | 0.101(2) / 0.133(2) NQS | – |
| Hg-Parameter, 16×16 | homogen | 0.120 | 0.05, das sind rund 40 % von $D$, derselbe Anteil wie bei freien Elektronen dort |
| Xu-Punkt, 12×12 | homogen, ungepaart | 0.063 | −0.003(1) |
| Xu-Punkt, 12×12 | **homogen, gepaart** | 0.061 | **+0.015(2)** |
| Xu-Punkt, 24×6 | homogen, gepaart (lange Welle) | 0.063(1) | **+0.026(2)** |
| Xu-Punkt, 24×6 | homogen, ungepaart (lange Welle) | 0.067(2) | −0.001(3) |
| Xu-Punkt, 24×8 | homogen, gepaart (lange Welle) | 0.066(1) | **+0.026(2)** |
| Xu-Punkt, 24×8 | homogen, ungepaart (lange Welle) | 0.067(3) | +0.002(2) |
| Xu-Punkt, 12×12 | Streifen, ungepaart (quer / entlang) | 0.013 / 0.021 | −0.004(1) / 0.006(1) |
| Xu-Punkt, 12×12 | Streifen, gepaart (quer / entlang) | 0.018 / 0.024 | −0.001(1) / 0.005(1) |
| attraktiv, 8×8, $n=7/8$ | s-Welle | 0.157(4) DQMC, 0.163(5) NQS | |
| Mott-Isolator, 4×4 | halb gefüllt | −0.017(4) NQS, −0.019 exakt | |
| **Hg1201 gemessen** | unterdotiert / optimal | **0.036 / 0.042** | |

Die Fehler in Klammern sind nur statistisch. Wie weit die Werte durch den Ansatz zu hoch liegen können, steht in Abschnitt 11.

**Lesart:**

- **Hg-Parameter, homogen:** ein guter Leiter, kein erkennbarer Supraleiter.
- **Xu-Punkt, homogen, gepaart:** Die transversale Antwort hat das richtige Vorzeichen an allen 10 Twists, ohne Paarung an fast keinem. Sichtbar sind 24(3) % von $D$, ein vollständig superfluider Mean-Field-Zustand zeigt unter denselben Bedingungen
  22(1) %. Mit doppelter Wellenlänge steigt der Anteil auf 42(3) % (24×6) und 40(4) % (24×8), erwartet sind 44 %. Beides ist mit voller Superfluidität verträglich, belegt aber nur mindestens etwa die Hälfte (Abschnitt 4).
- **Streifen:** Die Paarung ändert die transversale Antwort um höchstens 0.003. Bei der kleineren Lücke dort ist auch nicht viel mehr zu erwarten.

---

## 10. Was in die Kette eingeht, und was offen ist

- **Eingegangen:** die gleichförmige Steifigkeit als obere, die transversale als untere Schätzung für $\rho_s$. In der Kette rechnen wir mit der gleichförmigen, nehmen also $\rho_s=D$ an.
- **Geprüft:** 24×6 und 24×8 gegen 12×12 am Xu-Punkt. Der sichtbare Anteil steigt von 24(3) auf 42(3) und 40(4) %, wie bei voller Superfluidität mit der Lücke des Ansatzes (Abschnitt 4). Die Annahme $\rho_s=D$ ist für den homogenen gepaarten Zustand damit verträglich, aber nicht bewiesen.
- **Offen:** Streifen mit Paarung bei weiteren Twists und längeren Wellen.

---

## 11. Wie genau sind unsere Steifigkeiten? Der Vergleich mit dem exakten 4×4

**Kurz:** Auf 4×4 ist die Energie unserer Zustände auf rund 1 % genau, die Steifigkeit im Mittel aber um 30–60 % zu groß (bei den Projektionszeiten, die wir auch auf großen Gittern verwenden). Das ist kein Messfehler. Es liegt daran, dass Energie und Steifigkeit verschiedene Teile des Zustands prüfen.

### Was wir verglichen haben

4×4 ist das größte Gitter, auf dem wir den Grundzustand bei dieser Dotierung ohne jede Näherung ausrechnen können. Wir nehmen 7+7 Elektronen (Dotierung 1/8) und $U=8$, einmal mit den Hüpftermen des Xu-Punkts ($t'=-0.2$), einmal mit denen von Hg1201 ($t'=-0.19$, $t''=0.18$). Gemessen wird die
lokale Ableitung $d\langle J_x\rangle/dA$ aus Abschnitt 5, ohne Paarung, am periodischen Rand und an mehreren Twists.

![Energie und Steifigkeit gegen die exakten Werte](fig/check44.png)

*Links die Energie, in der Mitte die Steifigkeit, rechts beide Fehler gegeneinander. Unter der Achse steht der Twist in Einheiten von $2\pi$. Offene Symbole: Parameter vom periodischen Rand übernommen. Gefüllte: an jedem Twist nachtrainiert. Schwarz: exakt.*

Im Mittel über die Ränder:

| | $\tau$ | Energiefehler, übernommen | Energiefehler, nachtrainiert | $\rho$ übernommen | $\rho$ nachtrainiert | $\rho$ exakt |
|---|---|---|---|---|---|---|
| Xu | 0.25 | 1.8 % | 1.1 % | 0.080 (+81 %) | 0.069 (+57 %) | **0.044** |
| Xu | 0.5 | 1.4 % | 0.9 % | 0.077 (+75 %) | 0.072 (+62 %) | |
| Xu | 1.0 | 0.6 % | 0.5 % | 0.051 (+16 %) | 0.056 (+26 %) | |
| Hg | 0.25 | 1.1 % | 0.6 % | 0.137 (+48 %) | 0.124 (+34 %) | **0.092** |
| Hg | 0.5 | 0.7 % | 0.5 % | 0.128 (+39 %) | 0.120 (+30 %) | |
| Hg | 1.0 | 0.3 % | 0.4 % | 0.101 (+9 %) | 0.106 (+15 %) | |

$\tau$ ist die Projektionszeit in VAFQMC. Die statistischen Fehler von $\rho$ sind meist kleiner als 0.001. Zwei unabhängige Trainings desselben Twists unterscheiden sich aber um bis zu 0.007.

**Was man abliest:**

- **$\rho$ ist fast immer zu groß**, an einzelnen Twists um mehr als das Doppelte. Unter dem exakten Wert liegt nur der Twist (0.222, 0.062).
- **Nachtrainieren hilft der Energie mehr als der Steifigkeit.** Bei $\tau=0.25$ und 0.5 sinkt der Energiefehler um 30 bis 45 %, der Fehler von $\rho$ um ein Sechstel bis knapp ein Drittel. Bei $\tau=1$ ändert es im Mittel nichts zum Guten. Die besonders kleinen Fehler der übernommenen Zustände dort waren zum Teil Zufall.
- **Am meisten hilft eine längere Projektion.** Sie kostet aber Vorzeichen: Auf 4×4 fällt es bei $\tau=1$ auf 0.2–0.4 (Twists), auf 12×12 ist schon bei $\tau\ge 0.625$ kaum noch etwas übrig (0.03).
- **Eine gute Energie garantiert nichts.** Am periodischen Rand (Xu) liegt die Energie bei $\tau=0.5$ nur 0.3 % zu hoch, $\rho$ aber 52 %. Bei Hg gehören dort 0.04 % zu 3 %.
- **NQS steht ähnlich da.** Am periodischen Rand (über die endliche Feldstärke $A=0.1$ gemessen) liegt $\rho$ um 50 % (Xu) und 4 % (Hg) zu hoch, bei Energiefehlern von 0.6 und 0.2 %.

### Warum die Energie den Fehler nicht zeigt

Die Steifigkeit ist die Differenz zweier Terme:

$$ \rho = \frac{1}{4N}\Big[\,\langle K\rangle - \Lambda\,\Big],\qquad \Lambda = 2\sum_n \frac{|\langle n|J|0\rangle|^2}{E_n-E_0}. $$

Der erste Term ist der diamagnetische aus Abschnitt 5: die Steifigkeit eines Zustands, der starr bleibt. Der zweite sagt, wie viel der Zustand nachgibt, wenn das Feld an ihm zieht. Das Feld mischt dabei angeregte Zustände bei. Angeregt wird nichts wirklich: Mit Feld gibt es einfach einen neuen
Grundzustand, und in den Zuständen ohne Feld ausgedrückt enthält er etwas von den angeregten.

Man kann sich jede Anregung als Feder denken. Hohe Anregungen sind harte Federn, niedrige sind weiche.

- **Die Energie straft Fehler an harten Federn.** Eine falsche Beimischung mit Gewicht $\varepsilon^2$ kostet $\varepsilon^2(E_n-E_0)$. Bei einer niedrigen Anregung ist das fast nichts.
- **Die Steifigkeit hängt an den weichen Federn.** Sie geben am meisten nach, wegen $1/(E_n-E_0)$.

Ein Zustand, der nur auf Energie trainiert ist, lernt also gerade die Teile am schlechtesten, von denen $\rho$ am stärksten abhängt.

Es kommt noch etwas hinzu. Auch der *exakte* Grundzustand gibt ein falsches $\rho$, wenn man ihn festhält: 0.142 statt 0.059 (Xu, periodisch). Ein Ansatz muss deshalb zweimal gut sein, ohne Feld und mit Feld. Trainiert und geprüft haben wir nur das erste. Am periodischen Rand hilft auch Nachtrainieren
unter dem Feld nicht: Die Parameter reagieren dort aus Symmetriegründen erst in zweiter Ordnung. Ein Versuch bestätigt das (0.088 statt 0.090).

### Wie viel der Ansatz nachgibt

Eine Schranke hilft beim Einordnen. Erlaubt man dem exakten Grundzustand nur eine einzige Art nachzugeben, nämlich durch Beimischen von $J|0\rangle$, so folgt

$$ \rho \;\le\; \rho_1 = \frac{1}{4N}\Big[\langle K\rangle - \frac{2\,\langle J^2\rangle^2}{\langle J\,(H-E_0)\,J\rangle}\Big]. $$

| periodisch, 4×4 | starr | $\rho_1$ | VAFQMC, $\tau=0.5$ | NQS | exakt |
|---|---|---|---|---|---|
| 7+7, Xu | 0.142 | 0.092 | 0.090 | 0.088 | **0.059** |
| 7+7, Hg | 0.243 | 0.208 | 0.206 | 0.207 | **0.200** |
| 5+5, $t'=0$ | 0.159 | 0.142 | – | 0.142 | **0.136** |

VAFQMC und NQS sind ganz verschieden gebaut und landen beide innerhalb von 4 % bei $\rho_1$. Sie geben also etwa so viel nach wie ein guter Grundzustand mit einer einzigen, mittleren Feder. Den Rest, die weichen Federn einzeln, erfassen sie kaum. Das ist eine Beobachtung an fünf Werten, kein Beweis.

### Die Probe: Wo liegen die weichen Federn?

Wenn das Bild stimmt, müssen bei Xu mehr weiche Federn zu $\Lambda$ beitragen als bei Hg, denn dort ist der Fehler größer. Vor der Rechnung hatten wir für Xu rund 40 % unterhalb von 2–3 $t$ erwartet, für Hg etwa die Hälfte davon. Exakt gerechnet:

| Anregungen unterhalb von | 2 $t$ | 3 $t$ | 4 $t$ | 8 $t$ | alle |
|---|---|---|---|---|---|
| Xu: Anteil am Strom $\langle J^2\rangle$ | 7 % | 18 % | 27 % | 50 % | 100 % |
| Xu: Anteil an $\Lambda$ | 32 % | 50 % | 62 % | 78 % | 100 % (0.083) |
| Hg: Anteil am Strom $\langle J^2\rangle$ | 0 % | 5 % | 9 % | 35 % | 100 % |
| Hg: Anteil an $\Lambda$ | 0 % | 11 % | 20 % | 56 % | 100 % (0.043) |

- **Xu wie erwartet:** Unter 3 $t$ liegt nur knapp ein Fünftel des Stroms, aber die Hälfte von $\Lambda$.
- **Bei Hg ist der Unterschied noch größer als erwartet:** Dort fehlen die weichen Federn fast ganz. Der größte Teil von $\Lambda$ kommt aus Anregungen oberhalb von 4 $t$, und die erfasst der Ansatz. Deshalb stimmt $\rho$ für Hg am periodischen Rand auf 3 %.
- **Das erklärt auch die Projektionszeit.** Nach der Zeit $\tau$ sind Anregungen oberhalb von etwa $1/\tau$ eingeschwungen. Bei $\tau=0.5$ ist das alles oberhalb von rund 2 $t$. Fehlt nur der Rest darunter, erwartet man für Xu 0.086, gemessen sind 0.090. Bei $\tau=1$ läge die Grenze bei 1 $t$, und darunter liegt auf diesem Gitter nichts mehr. Gemessen sind noch 0.071 statt 0.059, die Grenze ist also weich.

Die Probe zeigt, wo die Beiträge zu $\Lambda$ liegen. Welche davon der Ansatz im Einzelnen verfehlt, zeigt sie nicht direkt.

### Was das für die großen Gitter heißt

Auf den großen Gittern fehlt der exakte Wert. Wir können nur $\tau$ ändern:

| ungepaart | $\tau=0.25$ | $\tau=0.375$ | $\tau=0.5$ |
|---|---|---|---|
| Xu, 12×12, periodisch | 0.0745(5) | 0.0765(3) | 0.074(2) |
| Xu, 8×8, antiperiodisch | 0.0580(3) | 0.0530(3) | 0.0516(4) |
| Hg, 12×12, Dotierung 1/8 | 0.089(1) | 0.092(1) | 0.084(3) |

- **Das entlastet uns nicht.** Auch auf 4×4 ändert sich $\rho$ zwischen $\tau=0.25$ und 0.5 wenig. Der große Schritt kommt erst danach, und dort ist auf 12×12 das Vorzeichen weg.
- **Man darf den 4×4-Fehler aber auch nicht übertragen.** Auf 4×4 drückt die Wechselwirkung $\rho$ am Xu-Punkt auf 0.28 des Werts freier Elektronen, unser VAFQMC auf 0.42. Auf 12×12 finden wir 0.33 bis 0.38. Der Fehler kann dort kleiner sein. Bekannt ist er nicht.
- **Die Richtung ist fast sicher:** Ein zu starrer Zustand gibt ein zu großes $\rho$. Unsere gleichförmigen Werte sind eher obere Schätzungen.
- **Für $T_c$** gilt dasselbe, denn $T_c$ ist proportional zu $\rho_s$. Liegt unser Modell über dem Experiment, kann ein Teil davon am Ansatz liegen und nicht am Modell.
- **Der Nachweis der Supraleitung** in der transversalen Antwort (Abschnitt 4) hat dasselbe Risiko: Auch dort gibt ein zu starrer Zustand zu große Werte. Dagegen spricht die Kontrolle ohne Paarung, die mit demselben Ansatz bei null liegt, wie es für ein Metall sein muss. Exakt geprüft haben wir die transversale
  Antwort nicht.

**Was helfen könnte:** freie Parameter, die direkt sagen, wie stark der Zustand auf das Feld reagiert, je einer pro Hüpfterm im Projektor und im Startzustand. Das haben wir inzwischen ausprobiert: Schon ein gemeinsamer Faktor auf dem Feld halbiert den 4×4-Fehler bei kurzer Projektion etwa. Ganz ersetzt er ein längeres $\tau$ nicht. Herleitung, Tests und Grenzen: [tutorial_feldfaktor.md](tutorial_feldfaktor.md).

---

## Anhang: Dateien

| Datei | Zweck |
|---|---|
| `code/tut_steifigkeit.py`, `fig_steifigkeit.py`, `fig_feld.py` | Beispiel und Abbildungen (gemessene Punkte aus `code/ref/`) |
| `code/bdg_rhoT_q.py`, `bdg_rhoT_protocol.py`, `bdg_rhoT_elongated.py` | Mean-Field: Wellenlänge, unser genaues Protokoll, gestreckte Zellen |
| `code/vafqmc_rho.py`, `vafqmc_par.py --rho_a --rho_q` | Messung in VAFQMC |
| `code/nqs_sbp.py --current` | Strom im NQS |
| `code/smoqy_read.py` (`rho_s0`, `rho_s`) | beide Schätzer in DQMC |
| `code/test_rho*.py` | exakte Tests |
| `code/fig_check44.py`, `ref/check44.json` | Vergleich mit dem exakten 4×4 (Abschnitt 11) |
| `code/ed_current_bound.py` | exakter Grundzustand, Schranke $\rho_1$ und Anregungsspektrum des Stroms |

## Quellen

Vollständige Angaben mit DOI: [literatur.md](literatur.md).

- W. Kohn (1964): Drude-Gewicht aus dem Twist. D. J. Scalapino, S. R. White, S. Zhang (1993): Metall, Isolator oder Supraleiter; die Unterscheidung aus Abschnitt 2.
- V. J. Emery, S. A. Kivelson (1995): Phasenschwankungen und $T_c$.
- Eindringtiefen von Hg1201: Mounce et al. (2013), Panagopoulos et al. (1999, 2003), van Heumen et al. (2007), Villard et al. (1999, zitiert nach Eley et al. 2019).
