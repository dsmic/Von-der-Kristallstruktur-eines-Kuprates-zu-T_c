# Cluster-DMFT: ein kleiner Cluster in einem selbst gebauten Kristall

Eine vierte Methode neben [VAFQMC](tutorial_vafqmc.md), [NQS](tutorial_nqs.md) und [DQMC](tutorial_dqmc.md). Sie rechnet mit nur vier Gitterplätzen und trotzdem im unendlichen Kristall, und sie liefert die [Steifigkeit](tutorial_steifigkeit.md) eines d-Wellen-Supraleiters ohne Vorzeichenproblem.
Dieses Tutorial erklärt das Verfahren von Grund auf, zeigt zwei Beispiele zum Nachrechnen (20 Sekunden und eine Minute), unsere Ergebnisse und wie weit man ihnen trauen darf. Stand 26.12.2026. Begriffe und Abkürzungen erklärt [grundbegriffe.md](grundbegriffe.md).

---

## 1. Worum es geht

Ein Kristall hat unendlich viele Plätze. Exakt rechnen kann man das Hubbard-Modell nur auf wenigen, bei uns auf 4×4. Alle anderen Methoden dieses Projekts vergrößern deshalb das Gitter und nehmen dafür Näherungen oder Rauschen in Kauf.

Die dynamische Molekularfeldtheorie (DMFT) geht den umgekehrten Weg. **Sie behält wenige Plätze, behandelt sie genau und ersetzt den Rest des Kristalls durch ein Bad**, aus dem Elektronen kommen und in das sie verschwinden können. Das Bad ist nicht frei gewählt. Es wird so lange angepasst, bis die
Plätze im Bad sich genauso verhalten wie die Plätze im Kristall, für den das Bad steht.

| | Gitter-Methoden (VAFQMC, NQS) | Cluster-DMFT |
|---|---|---|
| Plätze | 72 bis 256 | 4, dazu ein Bad |
| Ränder, Schaleneffekte | stören | keine, der Kristall ist unendlich |
| Wechselwirkung im Cluster | genähert (Ansatz, Projektion) | exakt |
| Ordnung über mehr als 2 Plätze (Streifen) | möglich | **ausgeschlossen** |
| Steifigkeit | aus der Energie im Feld | aus der Greenschen Funktion |

Die beiden Wege haben also **verschiedene Fehler**. Das macht den Vergleich wertvoll.

---

## 2. Die Idee in drei Schritten

### 2.1 Das Vorbild: ein Magnet im mittleren Feld

Im Ising-Magneten spürt jeder Spin seine Nachbarn. Die Molekularfeldtheorie ersetzt sie durch ein mittleres Feld $h=zJm$. Ein einzelner Spin im Feld ist leicht zu lösen: $m=\tanh(h/T)$. Weil alle Spins gleich sind, muss die so berechnete Magnetisierung dieselbe sein, die das Feld erzeugt. Man rechnet
im Kreis, bis sich nichts mehr ändert. Das nennt man **Selbstkonsistenz**.

### 2.2 Von einer Zahl zu einer Funktion der Zeit

Bei Elektronen reicht eine Zahl nicht. Ein Platz kann leer, einfach oder doppelt besetzt sein und wechselt ständig zwischen diesen Zuständen. Entscheidend ist, *wie schnell* ein Elektron ihn verlässt und wiederkommt. Das mittlere Feld wird deshalb eine **Funktion der Frequenz**, die Hybridisierung
$\Delta(i\omega)$. Daher das Wort „dynamisch“.

Man kann sie sich ganz handfest vorstellen: Der Platz ist an einige zusätzliche Orbitale angeschlossen, das **Bad**. Orbital $l$ hat die Energie $\varepsilon_l$, der Übergang dorthin die Stärke $V_l$. Dann ist

$$\Delta(i\omega)=\sum_l\frac{V_l^2}{i\omega-\varepsilon_l}.$$

Die Größen, mit denen man rechnet:

| Zeichen | Name | anschaulich |
|---|---|---|
| $G(i\omega)$ | Greensche Funktion | Antwort auf „ein Elektron dazu, später wieder weg“ |
| $\Sigma(i\omega)$ | Selbstenergie | alles, was die Wechselwirkung an dieser Antwort ändert |
| $\Delta(i\omega)$ | Hybridisierung | der Einfluss der Umgebung |
| $Z$ | Quasiteilchengewicht | Anteil eines Elektrons, der sich noch wie ein freies Teilchen bewegt: 1 ohne Wechselwirkung, 0 im Isolator |

Für ein Orbital mit Energie $\varepsilon$ und chemischem Potential $\mu$ gilt

$$G(i\omega)=\frac{1}{i\omega+\mu-\varepsilon-\Delta(i\omega)-\Sigma(i\omega)},\qquad Z=\Big(1-\frac{\operatorname{Im}\Sigma(i\omega)}{\omega}\Big)^{-1}\ \text{für}\ \omega\to0 .$$

Die imaginäre Frequenz $i\omega$ ist nur ein Rechentrick: Auf dieser Achse sind alle Funktionen glatt. Auf der reellen Achse bestünden sie bei einem endlichen Bad aus lauter scharfen Spitzen.

### 2.3 Die eine Näherung

> **DMFT nimmt an, dass die Selbstenergie nur innerhalb des kleinen Stücks wirkt**, das man genau rechnet. Zwischen den Stücken bewegen sich die Elektronen so frei wie ohne diese Korrektur, die Hüpfterme bleiben aber vollständig erhalten.

Für unendlich viele Nachbarn ist das exakt (Metzner und Vollhardt 1989; Georges und Kotliar 1992). In zwei Dimensionen ist es eine Näherung. Sie wird besser, wenn man das Stück vergrößert.

Damit steht die Schleife fest:

![Kristall, Cluster mit Bad und die Rechenschleife](fig/dmft_schema.png)

*Links: Der Kristall wird in 2×2-Stücke zerlegt, alle mit derselben Selbstenergie. Mitte: ein Stück mit seinem Bad; gezeichnet sind die 16 Badzustände unserer kleineren Rechnung, je vier pro Clusterimpuls $K$. Rechts: die Schleife.*

---

## 3. Erstes Beispiel: ein einzelner Platz, 20 Sekunden

```bash
python code/tut_cdmft.py -v
```

Das Skript hat keine 50 Zeilen und enthält alles: Bad, exakte Lösung, Selbstkonsistenz. Es rechnet das halb gefüllte Hubbard-Modell auf dem Bethe-Gitter. Das ist ein Baum mit unendlich vielen Nachbarn, halbe Bandbreite $D=1$. Dort ist DMFT exakt, und die Selbstkonsistenz ist besonders einfach:
$\Delta(i\omega)=\tfrac{D^2}{4}G(i\omega)$. Das Bad hat fünf Orbitale, der größte Sektor 400 Zustände.

**Zuerst die Probe ohne Wechselwirkung:** Bei $U=0$ kommen $Z=1$ und Doppelbesetzung $1/4$ heraus, wie es sein muss. Die Greensche Funktion weicht um höchstens 0.031 vom exakten Halbkreis ab. Das ist der Preis für fünf Orbitale statt eines Kontinuums.

Dann mit Wechselwirkung:

| $U/D$ | $Z$ | Doppelbesetzung | Iterationen |
|---|---|---|---|
| 0.5 | 0.924 | 0.208 | 13 |
| 1.0 | 0.731 | 0.167 | 10 |
| 2.0 | 0.278 | 0.085 | 17 |
| 2.5 | 0.109 | 0.047 | 31 |
| 3.0 | 0.019 | 0.019 | 65 |
| 3.5 | 0.0001 | 0.011 | 100 |

![Quasiteilchengewicht und Doppelbesetzung gegen U](fig/dmft_bethe.png)

*Mit wachsender Abstoßung werden die Elektronen schwerer, bei $U\approx3D$ bleiben sie stehen: der Mott-Übergang. Gepunktet: der genaue Wert $U_c=2.94\,D$ aus der numerischen Renormierungsgruppe (Bulla 1999).*

Drei Dinge kann man hier lernen, die später wiederkehren:

1. **Fünf Badorbitale genügen**, um den Übergang ungefähr an die richtige Stelle zu setzen.
2. **Nahe am Übergang braucht die Schleife viel länger** (100 statt 10 Iterationen). Langsame Konvergenz ist oft ein Zeichen dafür, dass zwei Zustände fast gleich gut sind.
3. **Ein einzelner Platz kennt keine Richtung.** Für ein Metall und einen Isolator reicht das. Für eine d-Welle nicht.

---

## 4. Warum vier Plätze: die d-Welle

In den Kupraten hat das Cooper-Paar in $x$-Richtung das entgegengesetzte Vorzeichen wie in $y$-Richtung. Auf einem einzelnen Platz lässt sich das nicht darstellen. Das kleinste Stück, das beide Richtungen enthält, ist das Quadrat aus **2×2** Plätzen (Lichtenstein und Katsnelson 2000).

**Clusterimpulse.** Auf vier Plätzen gibt es vier Impulse, und jeder steht für ein Viertel der Impulse des Kristalls:

| $K$ | Bereich | Paarung |
|---|---|---|
| $(0,0)$ | Zentrum | null |
| $(\pi,\pi)$ | Ecke | null |
| $(\pi,0)$ | Antiknoten in $x$: hier ist die Lücke am größten | $+$ |
| $(0,\pi)$ | Antiknoten in $y$ | $-$ |

Die d-Welle bedeutet also einfach: Die Paarung sitzt in zwei der vier Bereiche und hat dort entgegengesetztes Vorzeichen. Wegen der Symmetrie sind $(\pi,0)$ und $(0,\pi)$ bis auf dieses Vorzeichen gleich, man muss nur drei Bereiche rechnen.

**Paare in der Rechnung.** Ein Supraleiter erhält die Teilchenzahl nicht. Der Trick von Nambu macht daraus wieder ein gewöhnliches Problem: Man zählt für Spin ab die *Löcher* statt der Elektronen. Aus „zwei Elektronen verschwinden im Kondensat“ wird „ein Elektron wird zum Loch“, also ein gewöhnlicher
Sprung. Alle Größen werden dadurch 2×2-Matrizen: auf der Diagonale das Normale, daneben das Anomale, die Paarung.

**Zwei Bauarten.** Wie setzt man das Quadrat in den Kristall ein? Dafür gibt es zwei gängige Antworten:

| | Cellular DMFT (Kotliar 2001) | DCA, *Dynamical Cluster Approximation* (Übersicht: Maier 2005) |
|---|---|---|
| das Quadrat | wird herausgeschnitten, behält offene Kanten | wird periodisch geschlossen |
| Selbstenergie | wirkt zwischen den vier Plätzen eines Stücks | ist in jedem der vier Impulsbereiche konstant |
| Preis | ein Nachbar jenseits der Kante zählt anders als einer im Quadrat | die Selbstenergie springt an den Bereichsgrenzen |

Für große Cluster stimmen beide überein. **Bei 2×2 tun sie es für die Steifigkeit überhaupt nicht** (Abschnitt 8.3). Die Schritte unten gelten für Cellular DMFT; DCA unterscheidet sich nur darin, wie das Band in die Schleife eingeht.

---

## 5. Die Rechnung Schritt für Schritt

### 5.1 Das Bad

Jeder Badzustand gehört zu einem Clusterimpuls und hat drei Zahlen: Energie $\varepsilon$, Kopplung an das Elektron $v_1$ und Kopplung an das Loch $v_2$. Ein $v_2\neq0$ heißt, dass auch das Bad gepaart ist. Weil die Paare Singuletts sind, treten die Zustände in Paaren auf: Zu $(\varepsilon;\,v_1,v_2)$ gehört
$(-\varepsilon;\,v_2,-v_1)$. Die Hybridisierung ist

$$\Delta_K(i\omega)=\sum_{l\in K}\frac{1}{i\omega-\varepsilon_l}\begin{pmatrix}v_{1l}^2&v_{1l}v_{2l}\\v_{1l}v_{2l}&v_{2l}^2\end{pmatrix}.$$

Mehr Badzustände beschreiben den Kristall besser, aber jeder verdoppelt nahezu den Aufwand:

| Badzustände | pro Clusterimpuls | Zustände im größten Sektor | mit Impulserhaltung |
|---|---|---|---|
| 8 | 2 | 12 870 | rund 3 200 |
| 16 | 4 | 2.7 Millionen | 0.68 Millionen |
| **24** | 6 | 601 Millionen | **150 Millionen** |

### 5.2 Die exakte Lösung

Gesucht sind der Grundzustand von Cluster und Bad und seine Greensche Funktion. Beides liefert das **Lanczos-Verfahren**. Es braucht nur eine Operation: den Hamiltonoperator auf einen Vektor anwenden.

- **Grundzustand:** Man startet mit einem beliebigen Vektor, wendet $H$ immer wieder an und macht das Ergebnis jeweils senkrecht zu den vorigen. In dieser Basis ist $H$ eine kleine dreidiagonale Matrix mit Einträgen $a_n$ und $b_n$, deren kleinster Eigenwert nach etwa hundert Schritten feststeht.
- **Greensche Funktion:** Man startet mit dem Grundzustand, dem ein Elektron hinzugefügt wurde. Die neuen $a_n$, $b_n$ ergeben sie direkt als Kettenbruch:

$$\langle\phi|\frac{1}{z-H}|\phi\rangle=\cfrac{\langle\phi|\phi\rangle}{z-a_0-\cfrac{b_1^2}{z-a_1-\cfrac{b_2^2}{z-a_2-\dots}}}$$

Den anomalen Teil bekommt man aus einer Mischung: Man fügt „Elektron plus Loch“ zugleich hinzu und zieht die beiden Einzelteile ab.

**Der Clusterimpuls bleibt erhalten.** Rechnet man nicht in Plätzen, sondern in $K$, zerfällt das Problem in vier getrennte Teile. Es wird viermal kleiner, und auf jeden Zustand wirken nur etwa 21 statt 75 Sprünge. Das macht 24 Badzustände auf einem einzelnen Rechner möglich.

### 5.3 Zurück zum Kristall

Aus der Greenschen Funktion folgt die Selbstenergie: Man zieht ab, was auch ohne Wechselwirkung da wäre. Diese Selbstenergie setzt man in *jedes* 2×2-Stück des Kristalls ein und mittelt über alle Impulse:

$$G_\text{Gitter}(i\omega)=\frac{1}{N_k}\sum_k\big[i\omega-h(k)-\Sigma(i\omega)\big]^{-1}.$$

$h(k)$ ist eine 8×8-Matrix (vier Plätze, Elektron und Loch) mit allen Hüpftermen $t$, $t'$, $t''$. **Hier kommen die Eigenschaften des Materials hinein und der unendliche Kristall ebenso.** Ein feines Impulsgitter kostet fast nichts, bei 64×64 Impulsen und 24 Badzuständen 0.2 % der Rechenzeit.

### 5.4 Das neue Bad

Das ideale Bad wäre $\Delta^\text{neu}=i\omega-h-\Sigma-G_\text{Gitter}^{-1}$. Mit endlich vielen Zuständen trifft man es nur ungefähr. Man passt $\varepsilon$, $v_1$ und $v_2$ so an, dass der Unterschied auf der imaginären Achse klein wird.

**Welche Frequenzen wie stark zählen, muss man selbst festlegen**, und das ist keine Nebensache:

| | Frequenzen | Gewicht |
|---|---|---|
| unsere erste Wahl | bis $2t$, Abstand $2\pi/50$ | kleine stärker, $1/\sqrt\omega$ |
| Wang et al. (2026) | bis $7.5t$, Abstand $2\pi/314$ | alle gleich |

Mit 16 Badzuständen verschiebt diese Wahl $\rho$ um 10 bis 30 %. In einem Fall entscheidet sie sogar, ob der Zustand supraleitet (Abschnitt 8.2). Alle Ergebnisse unten verwenden die Gewichte von Wang et al., wenn nichts anderes dasteht.

### 5.5 Mischen, bis nichts mehr passiert

Übernimmt man das neue Bad ganz, schwingt die Rechnung leicht hin und her. Üblich ist, nur einen Teil zu übernehmen. Besser ist die **Anderson-Mischung**: Sie merkt sich die letzten Iterationen und berechnet daraus, wohin die Reise geht, ähnlich wie das Newton-Verfahren. Das chemische Potential wird
gleich mit eingestellt, damit die gewünschte Dotierung herauskommt.

| Hg bei Dotierung 0.125, 16 Badzustände | Iterationen | $\rho$ |
|---|---|---|
| lineare Mischung (60 %) | 15 | 0.0444 |
| Anderson-Mischung | **7** | 0.0444 |

![Verlauf der Iterationen und Abhängigkeit vom Gitter](fig/dmft_konvergenz.png)

*Links: Änderung des Bades pro Iteration mit beiden Mischungen. Rechts: Steifigkeit gegen das Impulsgitter der Auswertung; mit zu wenigen Frequenzen (offene Punkte) springt sie, sobald ein Gitterpunkt fast auf einem Knoten der d-Welle liegt (Abschnitt 9).*

---

## 6. Zweites Beispiel: ein d-Wellen-Supraleiter in einer Minute

Mit nur 8 Badzuständen läuft die ganze Rechnung in etwa einer Minute, hier mit den Hüpftermen von Hg1201 bei Dotierung 0.125 und $U=8t$:

```bash
cd code
export BETA=314 WP=0 WC=7.5            # Gewichte des Fits wie bei Wang et al.
NBK=1 ANDERSON=4 MIX=.8 python cdmft_k.py -0.19 0.18 0.125 hg8.json 8
python cdmft_rho.py hg8.json           # Steifigkeit, sorgfältig ausgewertet
```

Die Ausgabe beginnt und endet so:

```
it  0 mu 1.8000 n 0.9199 (lattice 0.9267) <cc> +0.0255 -0.0255 d 0.0323 change 1.49e-01 fit 9.26e+00 ...
it  6 mu 1.6707 n 0.9070 (lattice 0.8748) <cc> +0.0390 -0.0390 d 0.0330 change 1.81e-04 fit 8.10e+00 ...
hg8.json: doping 0.125  rho 0.0454  (refinement levels: 0.0454 0.0454 0.0454 0.0454)
```

**So liest man sie:**

| Angabe | Bedeutung | gut, wenn |
|---|---|---|
| `n` und `lattice` | Elektronen pro Platz im Cluster und im Kristall | beide gleich; der Unterschied zeigt den Fehler des Bades |
| `<cc>` | Paaramplitude auf einer $x$- und einer $y$-Bindung | entgegengesetzt gleich: d-Welle |
| `d` | Doppelbesetzung | – |
| `change` | Änderung des Bades in dieser Iteration | unter $2\cdot10^{-4}$ |
| `fit` | Rest der Anpassung | klein; vergleichbar nur bei gleichen Einstellungen |
| `rho` | Steifigkeit in unserer Konvention, Einheit $t$ | auf allen Verfeinerungsstufen gleich |

Die Paarung haben wir im Bad des ersten Schritts vorgegeben. Danach hält sie sich selbst: Wäre der normale Zustand der stabile, würde sie von Iteration zu Iteration kleiner und verschwände.

**Und jetzt mit mehr Bad:**

| Badzustände | $\rho$ | Paaramplitude | Cluster gegen Kristall ($n$) |
|---|---|---|---|
| 8 | 0.045 | 0.039 | 0.907 / 0.875 |
| 16 (`NBK=2`) | 0.054 | 0.024 | 0.875 / 0.875 |
| 24 (`NBK=3`) | 0.051 | 0.021 | 0.875 / 0.875 |

Acht Badzustände zeigen das Richtige, aber die Paarung ist fast doppelt so groß wie mit 24. **Eine einzelne Rechnung mit kleinem Bad sagt nicht, wie weit sie danebenliegt. Das zeigt erst der Vergleich.**

---

## 7. Die Steifigkeit

### 7.1 Die Formel

Ein Vektorpotential $A$ gibt jedem Sprung in $x$-Richtung die Phase $e^{iA}$ ([tutorial_steifigkeit.md](tutorial_steifigkeit.md)). Die Steifigkeit ist die Krümmung der Energie darin, oder gleichbedeutend die Ableitung des Stroms:

$$D_s=\frac{1}{N_c}\frac{d^2\Omega}{dA^2}\Big|_{A=0},\qquad \rho=\frac{D_s}{4}.$$

Der Faktor 4 kommt von unserer Konvention $E(A)-E(0)=2N\rho A^2$. In der Literatur zur Cluster-DMFT steht meist $D_s$.

Der Strom ergibt sich aus der Greenschen Funktion des Kristalls. Abgeleitet erhält man zwei Beiträge, die gegeneinander arbeiten:

$$D_s=\frac{1}{N_c}\frac{1}{N_k}\sum_k\int\frac{d\omega}{2\pi}\operatorname{Tr}\Big[\underbrace{h''\,G}_{\text{diamagnetisch}}+\underbrace{h'\,G\,\big(h'+\Sigma'\big)\,G}_{\text{paramagnetisch}}\Big],$$

wobei ein Strich die Ableitung nach $A$ bedeutet. Der erste ist die Antwort eingefrorener Elektronen, der zweite ihr Ausweichen.

### 7.2 Der Haken: Auch die Selbstenergie spürt das Feld

Die Selbstenergie verbindet Plätze innerhalb des Quadrats. Auch sie bekommt im Feld eine Phase, daher das $\Sigma'$. Lässt man es weg, verletzt man die Eichinvarianz: Dann hätte sogar ein Isolator eine Steifigkeit. Wang et al. (2026) drehen deshalb die ganze Selbstenergie mit,
den normalen und den Paarungsteil:

$$\Sigma(A)=V\,\Sigma(0)\,V^\dagger,\qquad V_i=e^{-i\tau_3Ax_i}.$$

Sie haben das gegen die volle Rechnung geprüft, bei der die ganze Schleife im Feld neu konvergiert wird. Der Unterschied liegt nach ihren Angaben bei wenigen bis etwa 10 %. Wir verwenden dieselbe Formel und haben die volle Rechnung nicht wiederholt.

In der DCA ist die Entsprechung $\Sigma_K(k+A)$. Im Inneren eines Impulsbereichs ändert sich dadurch nichts, an den Grenzen aber springt die Selbstenergie, und diese Sprünge tragen bei. Bei halber Füllung ($U=8t$) sind das $-0.065$ gegen $+0.065$ aus dem Inneren, zusammen genau null, wie es für einen Isolator sein muss.

### 7.3 Wie stark darf das Feld sein?

An den Knoten hat die d-Welle keine Lücke. Schon ein kleines Feld bricht dort Paare auf und senkt die Steifigkeit:

![Steifigkeit gegen die Stärke des Testfelds](fig/dmft_feld.png)

*Steifigkeit gegen die Feldstärke $A$ (Dotierung 0.125). Offen am linken Rand: der Grenzfall $A\to0$. Bei $t'=t''=0$ und am Xu-Punkt macht das Feld fast nichts aus.*

Die Definition verlangt $A\to0$. Wang et al. messen mit $A=0.01$. **Wer beide Zahlen vergleicht, vergleicht verschiedene Größen.** Bei $t'=-0.3$ und 24 Badzuständen sind es 0.070 und 0.054. Wir haben eine Weile nach einem Fehler gesucht, der keiner war.

### 7.4 Ist das wirklich Supraleitung?

Die Formel hat dieselbe Schwäche wie jede gleichförmige Messung: Auch ein Metall kann eine Antwort zeigen. In der Cluster-DMFT erkennt man den Unterschied leichter als auf endlichen Gittern. **Der Zustand ist supraleitend, wenn die Paaramplitude nach vielen Iterationen stehen bleibt.** Verschwindet sie, ist die
ausgegebene Zahl keine Suprastromsteifigkeit, auch wenn sie groß ist.

---

## 8. Unsere Ergebnisse

### 8.1 Nachgerechnet: Wang et al.

Der erste Zweck war, die Ergebnisse einer anderen Gruppe mit einem unabhängig geschriebenen Programm zu treffen. Mit denselben Gewichten im Fit und demselben Feld $A=0.01$, Cellular DMFT, $U=8t$:

| Hüpfterme | Dotierung | wir, 16 Badzustände | wir, 24 | Wang et al., 24, $D_s/4$ |
|---|---|---|---|---|
| $t'=t''=0$ | 0.125 | 0.040 | 0.033 (unser Fit) | 0.037(2) |
| $t'=t''=0$ | 0.16 | 0.055 | – | 0.053 |
| $t'=-0.3$, $t''=0.2$ | 0.125 | 0.061 | 0.054 (unser Fit) | 0.055(2) |
| $t'=-0.3$, $t''=0.2$ | 0.16 | 0.060 | **0.058** | 0.056 |

(Die Werte von Wang et al. sind aus deren Abbildung 1 abgelesen.) **Alle Punkte liegen innerhalb von rund 10 %.**

### 8.2 Hg1201 und der Xu-Punkt in Cellular DMFT

Jetzt im Grenzfall $A\to0$:

| Hüpfterme | Dotierung | 16 Badzustände | 24 Badzustände | Paaramplitude (24) |
|---|---|---|---|---|
| **Hg1201** ($-0.19$, $0.18$) | 0.125 | 0.054 | **0.051** | 0.021 |
| **Hg1201** | 0.16 | 0.065 | – | 0.023 (16) |
| **Xu-Punkt** ($-0.2$, $0$) | 0.125 | 0.034 | **0.028** | 0.021 |
| **Xu-Punkt** | 0.16 | 0.043 | – | 0.025 (16) |

![Steifigkeit und Paaramplitude gegen Dotierung](fig/dmft_ergebnis.png)

*Links: Steifigkeit in Cellular DMFT ($A\to0$), gefüllt 16, offen 24 Badzustände; schwarze Rauten: gemessen an Hg1201 ([weg_hg1201_tc.md](weg_hg1201_tc.md), Abschnitt 1). Rechts: Paaramplitude pro Bindung (16 Badzustände).*

- **Mit 24 Badzuständen ist die Wahl der Fit-Gewichte fast egal:** Hg 0.051 mit beiden, Xu 0.026 und 0.028. Mit 16 streuen die Werte um bis zu 30 %.
- **Eine Ausnahme mahnt zur Vorsicht:** Bei $t'=-0.3$ und Dotierung 0.16 verschwindet die Paarung mit unseren ersten Gewichten, mit 16 und mit 24 Badzuständen. Mit denen von Wang et al. bleibt sie stabil. Ob ein Punkt supraleitet, kann also an einer technischen Wahl hängen.
- **Starke Paarung bedeutet nicht große Steifigkeit.** Mit der Dotierung sinkt die Paaramplitude, und $\rho$ steigt.

**Die Selbstenergie zeigt, wo die Elektronen schwer werden:**

![Selbstenergie der drei Clusterimpulse](fig/dmft_selbstenergie.png)

*Hg1201-Hüpfterme, 16 Badzustände. Links und Mitte: Je steiler die Kurve bei kleinen Frequenzen fällt, desto schwerer die Elektronen in diesem Bereich. Rechts: der Paarungsteil am Antiknoten; er ist bei kleinen Frequenzen am größten und verschwindet bei Frequenzen von der Größenordnung $t$.*

### 8.3 Die Gegenprobe mit DCA: Der Einbau des Clusters entscheidet mit

Dieselben vier Plätze, dasselbe Bad, derselbe Löser, nur periodisch geschlossen statt mit offenen Kanten ($A\to0$; 16 und 24 ist die Zahl der Badzustände):

| Hüpfterme | Dotierung | Cellular DMFT, 16 | DCA, 16 | Cellular DMFT, 24 | DCA, 24 |
|---|---|---|---|---|---|
| $t'=t''=0$ | 0.125 | 0.040 | **0.064** | 0.033 (unser Fit) | **0.060** |
| **Xu-Punkt** | 0.125 | 0.034 | **0.063** | 0.028 | **0.060** |
| **Hg1201** | 0.125 | 0.054 | **0.080** | 0.051 | **0.076** |
| $t'=-0.3$, $t''=0.2$ | 0.125 | 0.065 | **0.082** | 0.070 (unser Fit) | – |
| $t'=t''=0$ | 0.16 | 0.055 | **0.072** | – | – |
| **Xu-Punkt** | 0.16 | 0.043 | **0.066** | – | – |
| **Hg1201** | 0.16 | 0.065 | **0.086** | – | – |
| $t'=-0.3$, $t''=0.2$ | 0.16 | 0.074 | **0.090** | 0.075 | – |

![Cellular DMFT gegen DCA](fig/dmft_dca.png)

*Steifigkeit in beiden Bauarten (Dotierung 0.125, 16 Badzustände).*

- **Bei Dotierung 1/8 liefert die DCA 25 bis 90 % mehr Steifigkeit.** Bei 0.16 sind es noch 20 bis 55 %. Das passt dazu, dass die Korrelationen mit mehr Löchern schwächer wirken und es dann weniger auf den Einbau ankommt.
- **Das Bad ist nicht der Grund.** Mit 24 Badzuständen bleibt der Abstand bestehen. Die Gewichte im Fit verschieben die DCA nur um 5 bis 7 %.
- **Die Paarung ist es auch nicht:** Die Amplituden pro Bindung unterscheiden sich um höchstens etwa 5 %, und beide Bauarten bestehen dieselben Proben (Abschnitt 9). Verschieden ist, wie gut die Elektronen dem Feld ausweichen können.

**Welche Bauart liegt näher an der Wahrheit?** Unsere erste Deutung war, dass die offenen Kanten der Cellular DMFT künstliche Anregungen erlauben und $\rho$ zu klein machen. Die Literatur mahnt zur Vorsicht:

- Isidori und Capone (2009) haben beide Bauarten an einem vereinfachten $t$-$J$-Modell geprüft, dessen exakte Lösung man kennt. Auf 2×2 traf dort die *Cellular DMFT* die Übergangstemperatur über fast den ganzen Dotierungsbereich, die DCA lag mindestens um den Faktor 2 zu hoch. Den Ordnungsparameter überschätzten beide, und die Autoren halten 2×2 für genaue Zahlen kaum für brauchbar. Bei 5×5 war die DCA genauer. Die Steifigkeit haben sie nicht untersucht.
- Haule und Kotliar (2007) fanden auf 2×2 mit beiden Bauarten qualitativ dasselbe, vor allem am $t$-$J$-Modell. In erweiterten Fassungen, die auch Spinschwankungen der Umgebung mitnehmen, lag das höchste $T_c$ in der DCA bei etwa $0.036\,t$, in der Cellular DMFT bei $0.026\,t$. Die Unterschiede in den Zahlen haben sie ausdrücklich nicht systematisch untersucht.
- Wang et al. (2026) begründen ihre Wahl der Cellular DMFT nicht.

> **Merksatz:** Mit 2×2 Plätzen legt die DMFT $\rho$ nur auf einen Faktor von etwa 1.2 bis 2 fest. Welches Ende stimmt, sagt sie nicht. Genauer wird es erst mit größeren Clustern.

### 8.4 Vergleich mit dem Experiment und mit unseren anderen Methoden

| | Dotierung | Cellular DMFT | DCA | andere Werte |
|---|---|---|---|---|
| **Hg1201** | 0.125 | 0.051 | 0.076 | gemessen: etwa 0.036 (interpoliert) |
| **Hg1201** | 0.16 | 0.065 (16) | 0.086 (16) | gemessen: 0.042 |
| **Xu-Punkt** | 0.125 | 0.028 | 0.060 | VAFQMC auf 12×12: 0.061 |

(24 Badzustände, wenn nichts anderes dasteht. Messwerte: Panagopoulos et al. 2003, siehe [weg_hg1201_tc.md](weg_hg1201_tc.md), Abschnitt 1.)

- **Beide Bauarten liegen für Hg1201 über dem Experiment**, um rund 50 % oder um etwa das Doppelte. Das kann am Einband-Modell mit diesen Parametern liegen oder an den nur vier Plätzen. Die Cellular DMFT liegt näher an der Messung. Das allein macht sie nicht richtiger.
- **Mit der Dotierung steigt die Steifigkeit wie im Experiment, aber verschieden stark:** gemessen etwa 17 % von 0.125 bis 0.16, Cellular DMFT 21 %, DCA 8 %.
- **Am Xu-Punkt trifft die DCA unseren VAFQMC-Wert**, Cellular DMFT liegt nur bei der Hälfte. Auch das ist kein Beweis: Auf 4×4 lag VAFQMC über dem exakten Wert ([tutorial_steifigkeit.md](tutorial_steifigkeit.md), Abschnitt 11), und beide Methoden könnten in dieselbe Richtung falsch liegen.

---

## 9. Prüfungen und Fallstricke

**Proben mit bekannter Antwort:**

| Probe | erwartet | Cellular DMFT | DCA |
|---|---|---|---|
| Mott-Isolator (halbe Füllung, $U=8t$) | $\rho=0$ | 0.0000 | 0.0000 |
| **dotierter Supraleiter mit Anziehung** ($U=-4t$, Dotierung 0.125), DQMC | 0.157(4) | 0.161 | 0.156 |
| Steifigkeit ohne Wechselwirkung mit fester d-Wellen-Lücke gegen die zweite Ableitung der Energie | gleich | 1.06306 / 1.06303 ($D_s$) | 0.19060 / 0.19057 |

Beide Bauarten bestehen alle Proben und unterscheiden sich bei $U=8t$ trotzdem um bis zum Doppelten. **Bestandene Proben zeigen, dass Formel und Programm stimmen. Sie zeigen nicht, dass vier Plätze genug sind.**

**Prüfungen des Programms** (`python code/test_cdmft.py`, `python code/cdmft_k.py test`):

| Prüfung | Ergebnis |
|---|---|
| Greensche Funktion bei $U=0$ gegen die direkte Matrixinversion | gleich auf $10^{-15}$ |
| $U=8$, kleines Bad: Lanczos gegen volle Diagonalisierung | gleich auf $3\cdot10^{-11}$ |
| Rechnung in Plätzen gegen Rechnung in Clusterimpulsen | gleich auf etwa $10^{-10}$ |
| Grafikkarte gegen CPU, 16 Badzustände | Greensche Funktion gleich auf $6\cdot10^{-8}$ |
| 24 Badzustände, eine ganze Iteration: Grafikkarte gegen CPU | alle ausgegebenen Stellen gleich |

**Worüber wir gestolpert sind:**

| Was geschah | Warum | Was hilft |
|---|---|---|
| Übereinstimmung mit dem Experiment auf 25 % gefeiert | kleines Bad, eine günstige Gewichtung im Fit und ein interpolierter Messwert | Gewichte und Bad variieren, zweite Bauart rechnen |
| Paarung verschwindet an einem Punkt | Gewichtung im Fit | mit gleichen Gewichten bis $7.5t$ wiederholen |
| 28 % Abstand zu Wang et al. | verschieden starkes Testfeld | bei gleichem $A$ vergleichen (Abschnitt 7.3) |
| Dotierung 0.152 statt 0.16, Paarung zu groß | Impulsgitter in der Schleife zu grob (12×12), flache Stelle des Bandes nahe der Fermi-Energie | 64×64; kostet fast nichts |
| $\rho$ springt zwischen −0.17 und 0.11 statt 0.059 zu ergeben | ein Gitterpunkt liegt fast genau auf einem Knoten der d-Welle, die Frequenzsumme ist dort zu grob | 480 statt 120 Frequenzen |
| mit 24 Badzuständen hängt $\rho$ vom Impulsgitter ab | wenige Impulse an den Knoten tragen sehr viel bei | Gitter nur dort verfeinern (`cdmft_rho.py`) |
| Konvergenz vorgetäuscht | die Paarung stirbt langsam, jede Änderung ist klein | Paaramplitude über die Iterationen verfolgen, strenge Abbruchgrenze |
| Krümmung bei endlichem $A$ falsch | das Feld verschiebt die Knoten, der Strom enthält einen Anteil $A\lvert A\rvert$ | Ableitung bei $A=0$ ausrechnen |

---

## 10. Selbst rechnen

| Programm | wofür |
|---|---|
| `code/cdmft.py` | Schleife, Gitter, Fit, Steifigkeit; einfacher Löser in Plätzen |
| `code/cdmft_k.py` | schneller Löser in Clusterimpulsen (empfohlen) |
| `code/cdmft_gpu.py` | derselbe Löser auf der Grafikkarte, für 24 Badzustände |
| `code/cdmft_dca.py` | DCA statt Cellular DMFT, gleiche Bedienung; `SOLVER=gpu` für die Grafikkarte |
| `code/cdmft_rho.py` | Steifigkeit einer gespeicherten Lösung mit verfeinertem Impulsgitter |

```bash
python code/cdmft_k.py  t' t''  Dotierung  ausgabe.json  U  [start.json]
```

Ein früheres Ergebnis als Startwert spart Iterationen. Hat es weniger Badzustände, werden die fehlenden ergänzt. Einstellungen über Umgebungsvariablen:

| Variable | Bedeutung | Vorgabe |
|---|---|---|
| `NBK` | Polpaare pro Clusterimpuls: 1, 2, 3 = 8, 16, 24 Badzustände | 3, in `cdmft.py` 2 |
| `WP`, `WC`, `BETA` | Fit: Gewicht $1/\omega^{WP}$, höchste Frequenz, Abstand $2\pi/$`BETA` | 0.5, 2, 50 (unsere erste Wahl; **empfohlen: 0, 7.5, 314**) |
| `PAIR=s` | Paarung am Platz, für anziehendes $U$ (dazu `KAPPA=1`) | d-Welle |
| `NK` | Impulsgitter in der Schleife | 64 |
| `ANDERSON`, `MIX` | Tiefe der Anderson-Mischung (0: linear), übernommener Anteil | je nach Programm |
| `TOL`, `ITER` | Abbruchgrenze, höchste Zahl der Iterationen | $2\cdot10^{-4}$ (GPU $10^{-3}$), 25 bis 40 |

**Aufwand, gemessen:**

| Badzustände | Rechner | Arbeitsspeicher | eine Iteration |
|---|---|---|---|
| 8 | Arbeitsplatzrechner | gering | rund 1 s |
| 16 | Arbeitsplatzrechner (24 Threads) | höchstens 5 GB | 17 s |
| 24 | Grafikkarte RTX 3060 | 5.3 GB auf der Karte | **12 min** |

Mit 24 Badzuständen auf der CPU braucht man 34 GB Arbeitsspeicher und mehrmals so lange. Auf der Karte liegen nur wenige Vektoren gleichzeitig: Der Grundzustand wird in einem zweiten Durchgang neu zusammengesetzt, statt alle Lanczos-Vektoren zu behalten.

---

## 11. Was die Methode nicht kann

- **Keine Streifen, kein Antiferromagnetismus.** Ein 2×2-Quadrat fasst keine Welle der Länge 8. Antiferromagnetismus hätte Platz, wir haben ihn ausgeschlossen. Der berechnete Zustand ist also der beste *homogene* Supraleiter, nicht unbedingt der Grundzustand des Modells. Andere Methoden finden bei $t'=t''=0$ Streifen
  statt Supraleitung (Qin 2020).
- **Nur kurze Reichweite.** Korrelationen über mehr als zwei Plätze fehlen in der Selbstenergie. Die Übergangstemperatur, bei der in der Cluster-DMFT die Paarung verschwindet, ist deshalb eine Molekularfeld-Größe und zu hoch. Phasenschwankungen kommen erst über die Steifigkeit hinein
  ([tutorial_dqmc.md](tutorial_dqmc.md), [tutorial_dwelle.md](tutorial_dwelle.md)).
- **Kein kontrollierter Fehler bei fester Clustergröße.** Ein größeres Bad verbessert die Lösung für 2×2, nicht den Cluster selbst. Wie viel das ausmachen kann, zeigt Abschnitt 8.3. Ein größerer Cluster kostet exponentiell mehr. Löser mit Monte Carlo kommen weiter, haben dann aber wieder ein Vorzeichenproblem (Übersicht: Gull 2011).
- **Nur Temperatur null**, jedenfalls mit unserem Löser. Wang et al. rechnen mit einem anderen auch bei endlicher Temperatur.

---

## 12. Was in die Kette eingeht, und was offen ist

- **Noch nichts eingegangen.** Die Ergebnisse für $T_c$ in [weg_hg1201_tc.md](weg_hg1201_tc.md) beruhen nicht auf der Cluster-DMFT.
- **Was wir gelernt haben:** Für das reine Modell mit Hg-Hüpftermen liefern die beiden Bauarten bei Dotierung 1/8 eine Steifigkeit von etwa 0.05 und 0.08, bei 0.16 von 0.065 und 0.086. Welche näher an der Wahrheit liegt, ist offen. Beides liegt über dem Experiment.
- **Offen:** größere Cluster (bei Isidori und Capone waren schon ein 2×3-Rechteck in Cellular DMFT und ein Kreuz aus fünf Plätzen in der DCA recht genau); die volle Rechnung im Feld; Antiferromagnetismus als Konkurrent.

---

## Anhang: Dateien

| Datei | Zweck |
|---|---|
| `code/tut_cdmft.py` | erstes Beispiel: DMFT für einen Platz |
| `code/cdmft.py`, `cdmft_k.py`, `cdmft_gpu.py`, `cdmft_dca.py`, `cdmft_rho.py` | die Programme (Abschnitt 10) |
| `code/test_cdmft.py` | exakte Tests |
| `code/fig_cdmft.py` | alle Abbildungen dieses Tutorials, läuft ohne Rohdaten |
| `code/cdmft_ref.py`, `code/ref/cdmft.json` | die gezeichneten Zahlen und wie sie entstanden sind |
| `code/runs/i9/run_cdmft*.sh`, `code/runs/v3060f/` | Startskripte der Produktion |

## Quellen

Vollständige Angaben mit DOI: [literatur.md](literatur.md).

- **Grundlagen:** W. Metzner, D. Vollhardt (1989): unendlich viele Nachbarn. A. Georges, G. Kotliar (1992): Abbildung auf ein Störstellenproblem. A. Georges et al. (1996): die Standardübersicht. R. Bulla (1999): $U_c$ des Mott-Übergangs.
- **Cluster:** A. I. Lichtenstein, M. I. Katsnelson (2000): d-Welle auf 2×2. G. Kotliar et al. (2001): Cellular DMFT. T. A. Maier et al. (2005): Übersicht über Cluster-Methoden.
- **Löser:** M. Caffarel, W. Krauth (1994): exakte Diagonalisierung mit angepasstem Bad. E. Gull et al. (2011): Monte-Carlo-Löser. D. G. Anderson (1965): die Mischung aus Abschnitt 5.5.
- **Supraleitung in Kupraten:** S. S. Kancharla et al. (2008): d-Welle und Antiferromagnetismus auf 2×2. O. Simard et al. (2019): Steifigkeit in der Cluster-DMFT.
- **Beide Bauarten im Vergleich:** K. Haule, G. Kotliar (2007); A. Isidori, M. Capone (2009).
- **Unser Vergleich:** Y. Wang, J. Wang, P. Törmä, K. Haule, arXiv:2611.39040 (2026).
- M. Qin et al. (2020): Streifen statt Supraleitung bei $t'=0$.
