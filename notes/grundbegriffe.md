# Grundbegriffe: was man für die anderen Texte braucht

Dieser Text steht vor allen Tutorials des Projekts ([weg_hg1201_tc.md](weg_hg1201_tc.md) gibt den Überblick). Er erklärt das Material, das Modell und die Wörter, die überall vorkommen. Quantenmechanik auf dem Niveau
einer Grundvorlesung genügt. Am Ende stehen ein [Glossar](#glossar) und eine [Liste mehrfach benutzter Symbole](#symbole). Stand 22.12.2026.

---

## 1. Kuprate

Kuprate sind Kristalle mit Ebenen aus Kupfer und Sauerstoff. In diesen Ebenen spielt sich die Supraleitung ab; der Rest des Kristalls hält sie auf Abstand und liefert oder entzieht Elektronen. Unser Beispiel ist
HgBa$_2$CuO$_{4+\delta}$, kurz **Hg1201**. Es hat nur eine solche Ebene pro Elementarzelle und trotzdem ein hohes $T_c$ von bis zu 97 K.

**Ohne Dotierung ist ein Kuprat ein Isolator.** Auf jeden Kupferplatz kommt dann genau ein Elektron, auf das es ankommt. Nach der einfachen Bändertheorie wäre das Band halb voll und das Material ein Metall. Die Elektronen stoßen sich aber so
stark ab, dass keines zum besetzten Nachbarn hüpfen kann. Das nennt man einen **Mott-Isolator**. Die Spins ordnen sich dabei abwechselnd auf und ab, das Material ist ein **Antiferromagnet**.

**Dotierung macht es leitend.** Baut man zusätzlichen Sauerstoff ein (das $\delta$ in der Formel), zieht er Elektronen aus den Ebenen. Es bleiben **Löcher**, und nun ist Platz zum Hüpfen. Die Dotierung $p$ ist die Zahl der
Löcher pro Kupferplatz. Oft steht stattdessen die **Füllung** $n=1-p$, die Zahl der Elektronen pro Platz. Dotierung 1/8 heißt also: auf acht Plätze kommen sieben Elektronen.

![Phasendiagramm eines Kuprats, Skizze](fig/gb_phasen.png){width=68%}

*Skizze, keine Messdaten. Blau: die übliche Näherungsformel für $T_c$ gegen die Dotierung, auf das Maximum von Hg1201 (97 K) gesetzt. Rauten: die beiden Proben, deren Steifigkeit wir zum Vergleich benutzen; ihre Dotierung ist aus dieser Formel abgelesen, nicht gemessen.*

Links vom Maximum heißt ein Kuprat **unterdotiert**, am Maximum **optimal dotiert**, rechts davon **überdotiert**.

---

## 2. Das Hubbard-Modell

Statt des ganzen Kristalls betrachten wir ein Quadratgitter, einen Platz pro Kupfer, und zwei Regeln: Elektronen hüpfen, und zwei auf demselben Platz kosten Energie.

$$H=-\sum_{i\neq j,\sigma}t_{ij}\,c^\dagger_{i\sigma}c_{j\sigma}+U\sum_i n_{i\uparrow}n_{i\downarrow}$$

- **Erster Teil, Hüpfen:** $c_{j\sigma}$ nimmt ein Elektron mit Spin $\sigma$ am Platz $j$ weg, $c^\dagger_{i\sigma}$ setzt es am Platz $i$ wieder ein. $t_{ij}$ ist $t$ für nächste Nachbarn, $t'$ über die Diagonale und $t''$ zum übernächsten Platz in gerader Linie.
- **Zweiter Teil, Abstoßung:** $n_{i\uparrow}$ und $n_{i\downarrow}$ zählen die Elektronen am Platz $i$. Nur wenn beide 1 sind, kostet es $U$. Mehr als zwei Elektronen passen wegen des Pauli-Prinzips nicht auf einen Platz.

![Regeln des Modells und mögliche Anordnungen](fig/gb_modell.png)

*Links: die Regeln. Daneben Momentaufnahmen als Skizze: Pfeile sind Elektronen mit Spin auf (blau) und ab (orange), Kreise sind Löcher. Rechts sammeln sich die Löcher in einer Linie, und die Spinordnung springt dort um. Das ist ein **Streifen**. Ein wirklicher Quantenzustand überlagert sehr viele solcher Bilder.*

Mehr ist es nicht. Schwer ist es, weil beide Teile gegeneinander arbeiten: Das Hüpfen will jedes Elektron über das ganze Gitter verschmieren, $U$ will die Elektronen voneinander fernhalten. Bei $U=8t$ gewinnt keiner klar.

### Ein Beispiel von Hand: zwei Plätze, zwei Elektronen

Ein Elektron mit Spin auf, eines mit Spin ab. Sie können auf verschiedenen Plätzen sitzen (Energie 0) oder auf demselben (Energie $U$). Für den Grundzustand genügen zwei Bausteine, die gleichmäßige Mischung der getrennten und die der doppelt besetzten Anordnungen. Das Hüpfen
verbindet sie:

$$H=\begin{pmatrix}0&-2t\\-2t&U\end{pmatrix},\qquad E_0=\frac{U}{2}-\sqrt{\frac{U^2}{4}+4t^2}.$$

| Zustand bei $U=8t$ | Energie | Anteil doppelt besetzt |
|---|---|---|
| Elektronen unabhängig, wie bei $U=0$ (Slater-Determinante) | $+2t$ | 50 % |
| Elektronen strikt getrennt | 0 | 0 % |
| **Grundzustand** | **$-0.472\,t$** | 5 % |

Daran sieht man schon fast alles, was später vorkommt:

- **Unabhängige Elektronen sind ein schlechter Ausgangspunkt.** Sie sitzen viel zu oft aufeinander. Fast alle unsere Methoden beginnen mit einem solchen Zustand und bringen den Elektronen dann bei, sich auszuweichen.
- **Variationsprinzip:** Jeder geratene Zustand hat eine Energie, die nie unter der wahren liegt. Deshalb gilt: tiefer ist besser. So vergleichen wir Zustände.
- **Magnetismus entsteht aus dem Ausweichen.** Bei *parallelen* Spins verbietet das Pauli-Prinzip die doppelte Besetzung ganz, und die Energie bleibt 0. Entgegengesetzte Spins gewinnen $0.47\,t$, für großes $U$ ungefähr $4t^2/U$. Deshalb stehen Nachbarn im undotierten Kuprat
  entgegengesetzt.

Bei zwei Plätzen ist das eine 2×2-Matrix. Bei 4×4 Plätzen mit fünf Elektronen pro Spin sind es schon 19 Millionen Zustände, bei 12×12 am Xu-Punkt eine Zahl mit 84 Stellen. Deshalb braucht man Näherungen und Zufallsverfahren.

---

## 3. Größenordnungen

Wir messen alle Energien in Einheiten von $t$. Für Hg1201 ist $t=0.461$ eV. Teilt man durch die Boltzmann-Konstante, sind das 5350 K.

| Größe | in $t$ | in meV | in K |
|--------------------------------------|---------|---------|---------|
| Abstoßung $U$ | 8 | 3700 | 43 000 |
| Hüpfen $t$ | 1 | 461 | 5350 |
| gemessene Lücke | 0.085 | 39 | 450 |
| Raumtemperatur | 0.056 | 26 | 300 |
| gemessene Steifigkeit | 0.036–0.042 | 17–19 | 190–225 |
| höchstes $T_c$ | 0.018 | 8.4 | 97 |
| Abstand zweier konkurrierender Zustände, pro Platz | 0.001 | 0.5 | 5 |

Die letzte Zeile zeigt das Problem des ganzen Felds: Die Gesamtenergie liegt am Xu-Punkt bei etwa $-0.74\,t$ pro Platz. Man muss sie auf rund ein Tausendstel genau kennen, um zu wissen, welcher Zustand gewinnt.

---

## 4. Supraleitung in drei Begriffen

**Paare und Lücke.** In einem Supraleiter bilden Elektronen Paare. Um eines aufzubrechen, braucht man eine Mindestenergie; sie wird durch die **Lücke** $\Delta$ bestimmt. Ein aufgebrochenes Paar hinterlässt ungepaarte Elektronen, die **Quasiteilchen**.

**s-Welle und d-Welle.** Bei der s-Welle ist die Lücke in alle Richtungen gleich. Kuprate haben eine **d-Welle**: Dreht man die Paar-Wellenfunktion um 90 Grad, wechselt sie das Vorzeichen. Dazwischen muss sie durch null gehen. Dort liegen die **Knoten**, und dort kostet das Aufbrechen eines Paars fast nichts.

![Lücke entlang der Fermi-Linie bei s- und d-Welle](fig/gb_luecke.png){width=88%}

*Links: die Fermi-Linie von Hg1201, also die Grenze zwischen besetzten und leeren Wellenvektoren. Liniendicke: Größe der d-Wellen-Lücke. Farbe: Vorzeichen der Paar-Wellenfunktion. Kreise: die vier Knoten. Rechts: dieselbe Lücke entlang eines Viertels der Linie. In der Nähe der Knoten reicht schon die Wärmeenergie, um Paare aufzubrechen.
(39 meV ist hier der Höchstwert über alle Wellenvektoren; die Fermi-Linie erreicht ihn nicht ganz.)*

**Phase und Steifigkeit.** Alle Paare eines Supraleiters schwingen im Gleichtakt; man sagt, sie haben eine gemeinsame **Phase**. Verdreht man sie von Ort zu Ort, kostet das Energie, und wie viel, sagt die **Steifigkeit** $\rho_s$. Ist sie groß, bleibt der Gleichtakt auch bei Wärme erhalten.
Ist sie klein, gerät er durcheinander, *obwohl es noch Paare gibt*. In den Kupraten ist sie klein. Deshalb ist sie der Dreh- und Angelpunkt dieses Projekts: $T_c=c\cdot\rho_s(0)\cdot t$. Alles Weitere steht in [tutorial_steifigkeit.md](tutorial_steifigkeit.md).

Ein Supraleiter braucht also zweierlei: Paare *und* Gleichtakt.

---

## 5. Kleine Gitter, Ränder und Twist

Wir rechnen auf Gittern von 4×4 bis 16×16 und 24×8 Plätzen. Damit kein Rand stört, schließt man das Gitter in beiden Richtungen: Wer rechts hinausläuft, kommt links wieder herein. Das ist ein **periodischer Rand** (PBC).

Man kann verlangen, dass ein Elektron bei jedem Umlauf eine Phase $\theta$ bekommt, einen **Twist**. Bei $\theta=\pi$ wechselt es das Vorzeichen; das ist der **antiperiodische Rand** (APBC). „APBC-x“ heißt: nur in x-Richtung.

![Ring mit Twist und erlaubte Wellenvektoren](fig/gb_ring.png){width=85%}

*Links: ein Ring aus 12 Plätzen. Rechts: Auf ihm sind nur 12 Wellenvektoren erlaubt. Ein Twist verschiebt sie alle um $\theta/L$ (hier $\pi/12$).*

Der Twist hat zwei ganz verschiedene Aufgaben:

1. **Mitteln.** Ein kleines Gitter kennt nur wenige Wellenvektoren. Rechnet man mit mehreren Twists und mittelt, tastet man das Band feiner ab.
2. **Messen.** Ein Twist drückt die Elektronen sanft in eine Richtung. Wie stark die Energie darauf antwortet, ist die *lokale* Steifigkeit, das Drude-Gewicht. Auch ein Metall hat eines. Ob es von einem Supraleiter kommt, zeigt erst ein quer gewelltes Feld ([tutorial_steifigkeit.md](tutorial_steifigkeit.md)). Verteilt man die Phase gleichmäßig auf alle Bindungen, trägt jede $A=\theta/L$, das **Vektorpotential**.

Weil es nur wenige Wellenvektoren gibt, füllt man die Zustände in Gruppen gleicher Energie, wie die Schalen eines Atoms. Ist die letzte Gruppe nur teilweise gefüllt (**offene Schale**), paaren die Elektronen dort schon bei der kleinsten Anziehung. Das sieht wie Supraleitung aus, ist aber keine:
[tutorial_schaleneffekt.md](tutorial_schaleneffekt.md).

---

## 6. Welche Methode wofür

| Methode | was sie liefert | wo sie aufhört | Text |
|-----------|------------------------------------|------------------------------------|----------------|
| **ED** | alles, exakt | bei etwa 16 Plätzen | (Vergleichswerte) |
| **DFT, Wannier, cRPA** | $t$, $t'$, $t''$, grob $U$ aus der Kristallstruktur | $U$ ist unsicher | [Struktur](tutorial_struktur.md) |
| **VAFQMC** | Grundzustand mit wenigen, physikalisch gewählten Parametern | Vorzeichenproblem bei Paarung | [VAFQMC](tutorial_vafqmc.md) |
| **NQS** | Grundzustand als neuronales Netz | Training teuer, Energie bei uns meist höher | [NQS](tutorial_nqs.md) |
| **DQMC** | Eigenschaften bei endlicher Temperatur, exakt bis auf Statistik | nur ohne Vorzeichenproblem, also bei Anziehung | [DQMC](tutorial_dqmc.md) |
| **Cluster-DMFT** | Paarung und Steifigkeit im unendlichen Kristall, ohne Vorzeichenproblem | kennt nur 2×2 Plätze genau, keine Streifen | [Cluster-DMFT](tutorial_cluster_dmft.md) |
| **effektives Modell** | $T_c$ aus Steifigkeit und Lücke | ist ein Modell, keine Lösung | [d-Welle](tutorial_dwelle.md) |

**Vorzeichenproblem:** Viele dieser Verfahren mitteln über Zufallsstichproben. Tragen sie mit Plus und Minus bei, heben sie sich fast auf, und übrig bleibt Rauschen. Das mittlere Vorzeichen $\langle s\rangle$ sagt, wie schlimm es ist: Bei 1 gibt es kein Problem.
Bei 0.05 bleibt nur ein Zwanzigstel des Signals, und man braucht rund $1/0.05^2=400$-mal so viele Stichproben.

---

## 7. Wie man unsere Zahlen liest

- **Fehler in Klammern:** $0.0146(18)$ heißt $0.0146\pm0.0018$. Die Klammer gilt für die letzten Ziffern und meint eine Standardabweichung (1σ). Sie enthält nur den statistischen Fehler, nicht die Fehler des Ansatzes oder des kleinen Gitters.
- **Wann ist etwas ein Unterschied?** Unter 2σ sprechen wir von „nicht unterscheidbar“, ab 3σ von „deutlich“.
- **Energien** stehen als $E$ (ganzes Gitter) oder $E/N$ (pro Platz). Abstände zwischen Zuständen sind fast immer pro Platz gemeint.
- **„12×12, 63+63“** heißt: 144 Plätze, 63 Elektronen mit Spin auf und 63 mit Spin ab. Das ist Füllung 126/144 = 7/8, also Dotierung 1/8.
- **Steifigkeiten** stehen in Einheiten von $t$ und folgen überall derselben Festlegung: $E(A)-E(0)=2N\rho A^2$.

---

## 8. In welcher Reihenfolge lesen

- **Eine halbe Stunde:** Kurzfassung und Abschnitt 1 in [weg_hg1201_tc.md](weg_hg1201_tc.md), dann dieser Text, dann der Rest des Gesamttexts.
- **Ein Nachmittag:** dieser Text → [Struktur](tutorial_struktur.md) (Abschnitte 1–3 und 8) → [Steifigkeit](tutorial_steifigkeit.md) (1–4) → [Schaleneffekt](tutorial_schaleneffekt.md) (Einstieg, 1, 2 und 5) → [Xu-Punkt](ergebnisse_xu_punkt.md) → [DQMC](tutorial_dqmc.md) (1–3) →
  [d-Welle](tutorial_dwelle.md) → [Gesamttext](weg_hg1201_tc.md) (6–10).
- **Selbst rechnen:** zuerst `python code/tut_steifigkeit.py` und `python code/kt_rg_qp.py --rho 0.042`. Danach das Beispiel 4×4 im [NQS-Tutorial](tutorial_nqs.md), dann [VAFQMC](tutorial_vafqmc.md), [DQMC](tutorial_dqmc.md) (4) und [Struktur](tutorial_struktur.md) (4).

---

## Glossar

| Begriff | Erklärung |
|--------------------|------------------------------------------------------------------------------|
| **AFQMC** | Quanten-Monte-Carlo mit Zufallsfeldern statt Wechselwirkung; filtert den Grundzustand durch lange Projektion heraus. Mit Dotierung meist Vorzeichenproblem |
| **ARPES** | Photoemission; misst Energie und Impuls der Elektronen, daher kennt man die Lücke |
| **Backflow** | Orbitale, die davon abhängen, wo alle anderen Elektronen sitzen |
| **BCS-Zustand** | einfachste Wellenfunktion eines Supraleiters, lauter gleiche Paare. Die Teilchenzahl ist darin nicht scharf; die **Projektion** wählt die richtige aus |
| **cRPA** | Verfahren, das berechnet, wie stark die übrigen Elektronen die Abstoßung $U$ abschwächen |
| **DFT** | Dichtefunktionaltheorie; berechnet die Bänder aus der Kristallstruktur |
| **diamagnetisch, paramagnetisch** | schwächt ein Magnetfeld ab / verstärkt es |
| **DMRG** | sehr genaues Verfahren für schmale, lange Gitter |
| **DQMC** | Monte Carlo bei endlicher Temperatur; exakt bis auf Statistik, wenn kein Vorzeichenproblem auftritt |
| **Drude-Gewicht $D$** | wie leicht sich die Elektronen gemeinsam in Bewegung setzen lassen. Metalle *und* Supraleiter haben eines |
| **ED** | exakte Diagonalisierung; löst das Modell vollständig, aber nur auf winzigen Gittern |
| **Eindringtiefe $\lambda$** | wie weit ein Magnetfeld in den Supraleiter hineinreicht; klein heißt steif |
| **Fermi-Linie** | Grenze zwischen besetzten und leeren Wellenvektoren; nur dort in der Nähe passiert etwas |
| **geschlossene, offene Schale** | die letzte Gruppe gleich tiefer Zustände ist voll / nur teilweise besetzt |
| **HFDS** | eine andere Bauart neuronaler Quantenzustände, mit zusätzlichen gedachten Teilchen |
| **homogen** | alle Plätze sind im Mittel gleich besetzt, also keine Streifen |
| **Hubbard–Stratonovich** | Rechentrick, der eine Wechselwirkung durch Zufallsfelder ersetzt |
| **kanonisch** | mit fester Teilchenzahl; bei uns meist: der VAFQMC-Ansatz *ohne* Paarung |
| **Kondensationsenergie** | Energiegewinn durch die Paarung; sehr klein gegen die Gesamtenergie |
| **Kosterlitz–Thouless (KT)** | Übergang in zwei Dimensionen, bei dem Wirbel den Gleichtakt der Paare zerstören |
| **Meißner-Effekt** | ein Supraleiter verdrängt Magnetfelder; bei uns als positive transversale Antwort sichtbar |
| **Mean-Field** | Näherung, in der jedes Elektron nur ein mittleres Feld der anderen spürt |
| **MinSR** | Trainingsverfahren für NQS: jeder Schritt berücksichtigt, wie stark sich der *Zustand* ändert, nicht nur die Parameter |
| **Nambu** | Schreibweise, die Elektronen und Löcher zusammenfasst; im Code: der Ansatz *mit* Paarung |
| **normal, Normalzustand** | Zustand ohne Paarung, dasselbe wie „ungepaart“; Gegenstück: gepaart, BCS |
| **NQS** | neuronaler Quantenzustand, eine Wellenfunktion als neuronales Netz |
| **Paarplateau, ODLRO** | Paare an weit entfernten Orten wissen voneinander: Die Paarkorrelation $P_d$ fällt mit dem Abstand nicht auf null, sondern bleibt auf einem festen Wert |
| **Roth-Punkt** | $U=4$, $t'=0$, Dotierung 1/6 auf 12×12, nach Roth et al. |
| **SBP** | die Bauart unseres NQS (symmetric backflow pairing) |
| **Slater-Determinante** | Wellenfunktion unabhängiger Elektronen; beachtet das Pauli-Prinzip, aber nicht die Abstoßung |
| **Streifen** | Löcher sammeln sich in Linien, dazwischen steht der Antiferromagnet |
| **suprafluid, superfluid** | fließt ohne Widerstand; gemeint ist der Teil der Steifigkeit, der wirklich vom Supraleiter kommt |
| **transversal** | quer: Das Feld ändert sich senkrecht zu seiner Richtung, wie bei einem Magnetfeld. Nur so trennt man Supraleiter und Metall |
| **Trotter-Fehler** | entsteht, wenn man Hüpfen und Abstoßung abwechselnd statt gleichzeitig wirken lässt; verschwindet mit kleineren Schritten |
| **varbench** | öffentliche Sammlung von Vergleichsenergien |
| **Wannier-Funktion** | Orbital an einem Platz, aus den Bändern gebaut |
| **Wirbel** | Punkt, um den sich die Phase der Paare einmal ganz herumdreht |
| **Xu-Punkt** | $U=8$, $t'=-0.2$, $t''=0$, Dotierung 1/8, nach Xu et al. |

---

## Symbole

Mehrere Buchstaben bedeuten je nach Text etwas anderes. Das ist in der Literatur so üblich, und wir haben es nicht vereinheitlicht.

| Symbol | meistens | aber auch |
|------|------------------------------|------------------------------------------------|
| $c$ | Faktor $T_c/\rho_s(0)$; $c_d$ für die d-Welle | Gitterkonstante (Struktur), Kopplung an die Zufallsfelder (VAFQMC), Vernichter $c_j$ |
| $\Delta_0$ | größte Lücke (d-Welle, DQMC) | Programmparameter in VAFQMC, **ein Viertel** der größten Lücke |
| $\Delta_d$ | Stärke der Paarung bei Xu et al. | keine Energie, nicht mit $\Delta_0$ verwechseln |
| $\delta$ | Lücke zwischen zwei Schalen | überschüssiger Sauerstoff in der Formel; in der Literatur auch die Dotierung |
| $J$ | gemessene Steifigkeit | Strom $\langle J\rangle$ |
| $\lambda$ | Eindringtiefe | Hilfsfeld-Kopplung (VAFQMC), Abfall mit dem Abstand (NQS) |
| $N$ | Zahl der Gitterplätze | Elektronen pro Spin (Schaleneffekt), Teilchenzahl (VAFQMC) |
| $n$ | Elektronen pro Platz | Zahl der Windungen der Paarphase (VAFQMC) |
| $d$ | Abstand der Ebenen (Steifigkeit) | Breite des Netzes (NQS) |
| $\rho$ | Steifigkeit; $\rho_s$ superfluid, $\rho_a$ lokal, $\rho_T$ transversal | |
| $\theta$ | Twist | Parameter des Netzes (NQS) |
| $\tau$ | imaginäre Zeit der Projektion | |

---

## Quellen

Abbildungen: [code/fig_grundbegriffe.py](../code/fig_grundbegriffe.py). Die Formel im Phasendiagramm ist $T_c/T_c^{\max}=1-82.6\,(p-0.16)^2$, die übliche Parabel für Kuprate. Die gemessenen Steifigkeiten leitet [tutorial_steifigkeit.md](tutorial_steifigkeit.md), Abschnitt 7, her; die Lücke von 39 meV
nennt [tutorial_dwelle.md](tutorial_dwelle.md). Literatur: [literatur.md](literatur.md).
