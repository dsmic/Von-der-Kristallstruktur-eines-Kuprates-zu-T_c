# Der Schaleneffekt auf endlichen Hubbard-Clustern

Ein kurzes Tutorial: was eine Fermi-Schale ist, wie man geschlossene Schalen findet, warum offene Schalen Paarung vortäuschen und warum geschlossene Schalen echte Supraleitung nicht verhindern.
Alle Bilder stammen aus [code/fig_schalen.py](../code/fig_schalen.py) (freie Fermionen bzw. BCS-Mean-Field, $t'=0$, 12×12). Wo Zahlen aus unseren VAFQMC-Läufen stammen, ist das angegeben.
Begriffe und Abkürzungen erklärt [grundbegriffe.md](grundbegriffe.md).

---

## Worum es geht

Aus der Chemie kennt man es: Edelgase reagieren kaum, weil ihre äußere Elektronenschale voll ist. Ein Atom mit angebrochener Schale dagegen geht leicht Bindungen ein.

Auf einem kleinen Gitter ist es genauso. Die Elektronen füllen die erlaubten Energieniveaus von unten auf, und viele Niveaus liegen in Gruppen genau gleich hoch:

- **Ist die letzte Gruppe voll** (geschlossene Schale), kostet jede Änderung Energie. Der Zustand ist stabil.
- **Ist sie nur teilweise besetzt** (offene Schale), können sich die Elektronen dort ohne Kosten umordnen. Dann genügt die kleinste Anziehung, und sie bilden Paare.

Das sieht aus wie Supraleitung, ist aber eine Eigenheit des kleinen Gitters. In einem echten Kristall liegen die Niveaus so dicht, dass es keine Schalen gibt. Wer Supraleitung auf kleinen Gittern sucht, muss deshalb zuerst nachsehen, ob die Schale geschlossen ist.

**Zum Lesen:** Wer nur das Wichtigste braucht, liest die Abschnitte 1, 2 und 5. Die Abschnitte 3, 4 und 6 begründen es mit Formeln und sind für Fortgeschrittene.

---

## 1. Schalen: diskrete k-Punkte an der Fermi-Fläche

Auf einem $L\times L$-Torus sind die erlaubten Impulse diskret:

$$k = \frac{2\pi(m+s)}{L},\qquad m = 0,\dots,L-1,$$

mit $s=0$ für periodische (PBC) und $s=\tfrac12$ für antiperiodische Randbedingungen (APBC) in der jeweiligen Richtung. Die Einteilchenenergien $\varepsilon_k = -2t(\cos k_x + \cos k_y)$ sind wegen der Gittersymmetrie (Drehungen, Spiegelungen) oft **mehrfach entartet**. Eine Gruppe entarteter Niveaus heißt *Schale*.

Füllt man $N$ Elektronen pro Spin ein, gibt es zwei Fälle:

* **geschlossene Schale:** Die letzte besetzte Schale ist voll. Zwischen dem höchsten besetzten und dem niedrigsten freien Niveau liegt eine endliche Lücke $\delta = \varepsilon_N - \varepsilon_{N-1} > 0$ (Niveaus aufsteigend sortiert, ab 0 gezählt). Der freie Grundzustand ist eindeutig.
* **offene Schale:** Die letzte Schale ist nur teilweise gefüllt, $\delta = 0$. Der freie Grundzustand ist entartet: Es gibt mehrere Möglichkeiten, die Elektronen auf die Schale zu verteilen.

![Erlaubte k-Punkte und Besetzung, 12×12](fig/schalen_kpunkte.png)

*Links: Roths Cluster (12×12 PBC, 60 Elektronen pro Spin). Die letzte Schale besteht aus den vier Punkten (±5π/6, 0), (0, ±5π/6); sie trägt drei Elektronen. Rechts: 12×12 mit antiperiodischen Randbedingungen in x und 58 Elektronen pro Spin. Die k-Punkte sind um eine halbe Gitterweite verschoben, die Schale ist voll, das nächste freie Niveau liegt 0.068 t höher.*

Die gestrichelte Linie ist die Fermi-Linie des Kontinuums bei derselben Füllung. Auf dem endlichen Gitter liegen nur einige wenige k-Punkte in ihrer Nähe. Genau dort entscheidet sich alles, was mit Paarung zu tun hat.

---

## 2. Wie man geschlossene Schalen findet

Das Rezept ist einfach. Für jede Randbedingung berechnet man das freie Spektrum, sortiert es und trägt die Lücke $\delta(N) = \varepsilon_N - \varepsilon_{N-1}$ gegen $N$ auf. Geschlossen ist eine Schale genau dort, wo $\delta(N) > 0$ ist.

```python
import numpy as np
from vafqmc import hopping            # Hopping-Matrix mit t', t'' und Randbedingungen (in code/ starten)
tp, tpp = 0.0, 0.0                    # t'/t und t''/t; Hg1201: -0.19, 0.18
for bc in ({}, {"apbcx": True}, {"apbcx": True, "apbcy": True}):
    e = np.linalg.eigvalsh(hopping(12, 12, tp, tpp, **bc))
    print(bc, [(N, round(e[N] - e[N-1], 3)) for N in range(50, 70) if e[N] - e[N-1] > 1e-6])
```

![Schalenlücke gegen Teilchenzahl, 12×12](fig/schalen_luecken.png)

*Lücke $\delta(N)$ pro Spin für 12×12, $t'=0$. Grau: der Füllungsbereich um n ≈ 0.83. Mit PBC gibt es zwischen 58 und 60 pro Spin keine geschlossene Schale, Roths 60 liegt mitten in einer offenen. Mit APBC-x sind 58 ($\delta = 0.068$) und 62 ($\delta = 0.096$) geschlossen, mit APBC-xy nur 60, dann aber mit der sehr großen Lücke 0.52.*

Worauf man bei der Auswahl achtet:

1. **Füllung:** möglichst nahe an der gewünschten Dotierung. 58 und 62 liegen symmetrisch um Roths Dotierung 1/6.
2. **Größe der Lücke:** Sie sollte klein sein, aber nicht null. Eine große Lücke wie bei APBC-xy (0.52 t) unterdrückt jede Paarung, die schwächer ist als sie, und verfälscht den Vergleich in die andere Richtung. Am Drude-Gewicht sieht man davon nichts: Es ist dort mit 0.200 so groß wie auf den Nachbarclustern. Das Verhältnis $\rho_T/D$ freier Elektronen schwankt von Cluster zu Cluster stark (0.13 bei 57, −0.12 bei 61, −0.29 bei APBC-x 58); im unendlichen Metall ist es null.
3. **Modellparameter:** Mit $t'$ und $t''$ verschieben sich die Schalen. Für die Hg-Parameter auf 12×12 ist APBC-x 58 geschlossen ($\delta = 0.036$), 62 dagegen offen. Die Suche muss deshalb für jeden Parametersatz neu laufen.
4. **Weitere Freiheitsgrade:** Ein beliebiger Twist $e^{i\theta}$ ($s \in [0,1)$) oder Rechteck-Cluster bieten mehr Möglichkeiten. Ein Twist macht die Wellenfunktion allerdings komplex.

Der Rest der Analyse hängt davon ab, dass man die Schalenstruktur *vorher* kennt.

---

## 3. Warum offene Schalen Paarung unterstützen (für Fortgeschrittene)

### 3.1 Das BCS-Argument

Im BCS-Zustand ist die Paaramplitude im k-Raum

$$u_k v_k = \frac{\Delta_k}{2E_k},\qquad E_k = \sqrt{\xi_k^2 + \Delta_k^2},\qquad \xi_k = \varepsilon_k - \mu .$$

Liegt ein k-Punkt genau auf dem Fermi-Niveau ($\xi_k = 0$), gilt **$u_k v_k = \tfrac12$, unabhängig davon, wie klein $\Delta_k$ ist**, solange $\Delta_k \neq 0$. Bei einer offenen Schale liegt das chemische Potential genau auf der Schale. Alle Schalenzustände sind dann schon für infinitesimales $\Delta$ maximal gepaart. Bei einer geschlossenen Schale liegt $\mu$ in der Lücke, $|\xi_k| \gtrsim \delta/2$ für alle $k$, und die Paaramplitude bleibt klein, solange $\Delta_k \ll \delta$.

(In diesem Text ist $\Delta_0$ der Parameter des Programms, $\Delta_k = 2\Delta_0(\cos k_x - \cos k_y)$. Die größte Lücke ist $4\Delta_0$.)

![Paaramplitude im k-Raum, offene gegen geschlossene Schale](fig/schalen_pk.png)

*$u_k v_k$ auf dem k-Gitter (d-Wellen-Vorzeichen in Farbe). Oben, $\Delta_0 = 0.005$: Bei offener Schale (links) sind die vier Schalenpunkte mit $|u_k v_k| = 0.44$ fast maximal gepaart. Das Muster ist scharf an der Fermi-Fläche gepeakt und wechselt unter 90°-Drehung das Vorzeichen. Bei geschlossener Schale (rechts) ist alles klein. Unten, $\Delta_0 = 0.15$: Beide Cluster sehen gleich aus.*

Das obere linke Bild erfüllt genau die Kriterien, die Roth et al. (arXiv:2511.07566) als „starken Beleg für Supraleitung“ werten: $p(k)$ ist an der Fermi-Fläche gepeakt, wechselt unter 90°-Drehung das Vorzeichen und ist zwischen 144 und 288 Plätzen ungefähr größenunabhängig. Beide Cluster haben dort dieselbe offene Schale bei $\mu = -0.2679$. Für das Bild genügt $\Delta_0 = 0.005$.

### 3.2 Die Paaramplitude als Funktion von $\Delta_0$

![d-Wellen-Paaramplitude gegen Δ₀](fig/schalen_paaramplitude.png)

*d-Wellen-Paaramplitude pro Platz, $\frac{1}{N}\sum_k \tfrac12 g_k u_k v_k$ mit $g_k = 2(\cos k_x - \cos k_y)$ und $\Delta_k = \Delta_0 g_k$, gegen $\Delta_0$. Offene Schale (orange): Für $\Delta_0 \to 0$ bleibt ein Plateau bei 0.023. Geschlossene Schale (blau) und Kontinuum (gestrichelt, 400×400): Beide gehen linear bzw. fast linear gegen null.*

Konkrete Werte:

| $\Delta_0$ | offen (PBC 60) | geschlossen (APBC-x 58) | 400×400 |
|---|---|---|---|
| $10^{-4}$ | $2.3\cdot10^{-2}$ | $3.7\cdot10^{-4}$ | $6.6\cdot10^{-4}$ |
| $10^{-3}$ | $2.4\cdot10^{-2}$ | $3.7\cdot10^{-3}$ | $4.8\cdot10^{-3}$ |
| 0.005 | $3.2\cdot10^{-2}$ | $1.8\cdot10^{-2}$ | $1.8\cdot10^{-2}$ |
| 0.1 | 0.153 | 0.160 | 0.153 |

Bei $\Delta_0 = 10^{-4}$ überschätzt die offene Schale die Paaramplitude des Kontinuums um den Faktor 35. Die geschlossene Schale unterschätzt sie nur um den Faktor 2.

### 3.3 Warum der Variationsalgorithmus darauf hereinfällt

Für das Variationsprinzip ist die offene Schale eine Einladung. Ein Zustand, der die Schale kohärent paart, kostet so gut wie keine kinetische Energie, denn alle beteiligten Niveaus sind entartet. Über die Wechselwirkung kann er aber Energie gewinnen. Auf die entartete Schale projiziert bevorzugt schon das abstoßende $U$ oft eine d-artige Paarkombination. Das ist entartete Störungstheorie erster Ordnung, auf 4×4 als „pair binding“ bekannt. Das Ergebnis ist eine *echte* Eigenschaft des endlichen Clusters. Sie sagt aber nichts über das unendliche System, denn ihr Gewicht skaliert wie $(\text{Schalenzustände}/N)^2$.

Unsere eigenen Läufe zeigen genau dieses Verhalten (12×12 PBC, 60+60, $U = 4$, projizierte d-BCS-VAFQMC):

* Gestartet mit $\Delta_0 = 0.2$ bzw. $0.5$, haben beide Läufe $\Delta_0$ auf **0.019 bzw. 0.020** heruntertrainiert, also auf ein $\Delta$, das gerade die Schale paart.
* Ein Zustand mit **festem** $\Delta_0 = 0.02$ zeigt ein $P_d$-Plateau von $4.4\cdot10^{-3}$. Das ist doppelt so viel wie beim „trainierten SC-Zustand“ und mehr als 20-mal so viel wie im freien Gas. Er hat dieselbe positive transversale Steifigkeit ($\rho_T/D = +0.036$) wie der trainierte Zustand.

Langreichweitiges $P_d$, ein „d-Wellen-$p(k)$“ und positives $\rho_T$: Auf einem offenen Cluster liefert ein Zustand mit beliebig kleiner Paarung alle drei Signale.

---

## 4. Geschlossene Schalen verhindern echte Supraleitung nicht (für Fortgeschrittene)

Daraus könnte man schließen, man habe das Problem nur verschoben: Die geschlossene Schale unterdrücke dann eben Supraleitung künstlich. Das stimmt nicht. Es gibt drei Gründe.

**(a) Die Lücke ist ein Auflösungslimit, kein Hindernis.** Die Schalenlücke $\delta$ ist ein Finite-Size-Effekt: Sie verschwindet für $L \to \infty$, je nach Füllung etwa wie $1/L$ bis $1/L^2$. Ein Supraleiter mit Lücke $\Delta_k \gg \delta$ an der Fermi-Fläche merkt von ihr praktisch nichts. In der Grafik oben fallen geschlossene Schale und Kontinuum schon ab $\Delta_0 \approx 0.005$ zusammen, bei $\Delta_0 = 0.1$ liegen alle drei Kurven übereinander. Unterdrückt wird nur Paarung, deren Lücke *kleiner* als die Niveauabstände des Clusters ist. Die könnte man auf diesem Cluster aber auch mit einer offenen Schale nicht von Schalenpaarung unterscheiden.

**(b) Die geschlossene Schale liegt näher am Kontinuum.** Auch im Bereich kleiner $\Delta_0$ unterschätzt die geschlossene Schale die Paaramplitude nur um einen Faktor ~2, während die offene sie um mehr als eine Größenordnung überschätzt (Tabelle oben). Für die Frage, wie sich das unendliche System verhält, ist der Cluster mit geschlossener Schale der bessere Vertreter. Er ist nicht neutral, aber konservativ.

**(c) Positivkontrolle mit echter Paarung.** Unser attraktives 4×4-Modell ($U = -4$, 5+5 Elektronen, PBC) ist eine geschlossene Schale mit der riesigen Lücke $\delta = 2t$. Trotzdem hat die projizierte BCS-VAFQMC dort die Paarung praktisch exakt gefunden: $\langle\Delta^2\rangle = 0.0366$ gegenüber ED 0.0363 und freiem Gas 0.0156, $P(2,2) = 0.0451$ gegenüber PQMC 0.0451. Eine echte Paarungsenergieskala setzt sich gegen jede Schalenlücke durch, die kleiner ist als sie selbst.

---

## 5. Praktische Regeln

1. **Vor jeder Rechnung die Schalenstruktur bestimmen** (Abschnitt 2). Bei offener Schale sind $P_d$-Plateau, $p(k)$ und $\rho_T/D$ als SC-Nachweis ungeeignet.
2. **Für den SC-Test geschlossene Schalen mit kleiner, aber endlicher Lücke wählen** und als Referenz einen Normalzustand auf *demselben* Cluster rechnen, z. B. kanonisch oder mit eingefrorener, verschwindender Paarung.
3. **Echte Paarung erkennt man an der Größenskalierung.** Über mehrere geschlossene Cluster wachsender Größe bleiben $P_d$-Plateau und $\rho_T(q_\mathrm{min})$ endlich. Ein Schaleneffekt fällt ab, die Paaramplitude wie $1/N$ und $P_d$ wie $1/N^2$, und auf geschlossenen Schalen gibt es ihn gar nicht.
4. **Den trainierten Paarparameter ansehen:** Schrumpft $\Delta_0$ auf die Größe der Niveauabstände an der Fermi-Fläche, ist das ein Warnsignal. Auf einer offenen Schale ist es die Signatur des Schaleneffekts, auf einer geschlossenen heißt es „keine Paarung“.
5. **Alternative:** Twist-Mittelung über viele Randbedingungen verschmiert die Schalen. Sie ist teurer, liefert aber direkt eine Näherung an das Kontinuum.

---

## 6. Wie groß wäre ein echtes Signal, und wie geht man zum Limes? (für Fortgeschrittene)

Als Maßstab dient die bisher sauberste 2D-Rechnung, Xu et al. (Science 2024, arXiv:2303.08376): U = 8, $t' = -0.2$, Lochdotierung 1/8, Paarfeld plus Twist-Mittelung plus doppelte Extrapolation. Sie finden $\Delta_d = 0.017(3)$. Ihr Paaroperator $\Delta_{ij} = (c_{i\uparrow}c_{j\downarrow} - c_{i\downarrow}c_{j\uparrow})/\sqrt2$ ist unser $b_{ij}$. Mit $D_i = \tfrac12\sum_\delta s_\delta b_{i,i+\delta}$ (vier Nachbarn) folgt $\langle D\rangle = 2\Delta_d$ und damit ein Plateau

$$P_d(\infty) = |\langle D\rangle|^2 = 4\Delta_d^2 \approx 1.2\cdot10^{-3}\quad(0.8 \ldots 1.6\cdot10^{-3}).$$

![P_d auf 12×12 im Vergleich zum Kondensat-Plateau](fig/pd_skalen_12x12.png)

*$P_d(0,r)$ auf 12×12 (U = 4, $t'=0$, unsere VAFQMC-Zustände) neben dem Plateau, das ein Kondensat mit Xus Stärke hätte. Schon das freie Gas auf der geschlossenen Schale liefert bei $r = 6$ $1.7\cdot10^{-3}$, der kanonische Zustand $1.3\cdot10^{-3}$. Auf einem einzelnen Cluster dieser Größe ist ein Kondensat also nicht vom Finite-Size-Untergrund zu trennen. Die offene Schale liegt mit $4.4\cdot10^{-3}$ weit darüber.*

Der Untergrund ist im Wesentlichen der unverbundene Anteil $G\cdot G$, also die Friedel-Oszillationen der Einteilchen-Greensfunktion. Er fällt mit dem Abstand ab, das Kondensat nicht. Unterscheiden kann man beide deshalb nur über die Größe. Die Abbildung zeigt am freien Gas, wie sich das Plateau-Mittel $\bar P_d$ (über $L/4 \le r \le L/2$) mit $L$ verhält:

![Untergrund gegen L und Extrapolation](fig/pd_limes.png)

*(a) Freies Gas für Hg-Parameter (blau) und Xus Parameter (orange). Offene Kreise sind einzelne geschlossene Schalen, Linien das Mittel über 24 zufällige Twists. (b) Extrapolation einer Metall-Serie (Hg) mit den für uns erreichbaren Größen L = 12–24 gegen $(12/L)^2$. Ein Supraleiter mit Xus Stärke müsste im violetten Band landen.*

Was man daraus lernt:

1. **Geschlossene Schalen liegen systematisch zu hoch.** Sie entsprechen hochsymmetrischen Twists, bei denen sich die Friedel-Oszillationen kohärent addieren. Für die Hg-Parameter ist der Untergrund bei L = 24 noch $\approx 1.3\cdot10^{-3}$. Eine Extrapolation über geschlossene Schalen von L = 12 bis 24 ergibt für ein *Metall* einen Achsenabschnitt von $+3.8\cdot10^{-4}$, ein Drittel des gesuchten Signals.
2. **Twist-Mittelung drückt den Untergrund stark,** ab L ≈ 18 auf eine Oszillation um null mit Amplitude $\lesssim 4\cdot10^{-4}$. Dieser Rest oszilliert aber mit $L$ (Friedel, $2k_F$). Eine naive lineare Extrapolation mit L = 12–24 trifft deshalb auch nur auf $\pm4\cdot10^{-4}$ genau (hier $-4.0\cdot10^{-4}$).
3. **Mit L ≤ 24 wäre ein Signal der Stärke 0.017 also gerade so erkennbar** (Signal $1.2\cdot10^{-3}$ gegen systematische Unsicherheit $\sim4\cdot10^{-4}$), aber nur mit Twist-Mittelung und nicht aus einem einzelnen Cluster.

Daraus ergibt sich ein praktikables Rezept:

* **Den Normalanteil abziehen.** $P_d^{\mathrm{vert}}(r) = P_d(r) - P_d^{GG}(r)$, wobei $P_d^{GG}$ aus der gemessenen Einteilchen-Greensfunktion *desselben* Zustands berechnet wird ([code/pd_wick.py](../code/pd_wick.py) kann das schon). Für das freie Gas ist das identisch null, für einen BCS-Zustand bleibt genau das Kondensat $|F|^2$. Das ist auch Roths $\bar C_p$-Konvention. Damit verschwindet der größte Teil des Untergrunds schon auf einem einzelnen Cluster. Übrig bleiben nur echte Wechselwirkungskorrelationen.
* **Twist-Mittelung mit 10–20 Twists** auf zwei bis drei Größen (16, 20, 24), mit dem kanonischen Normalzustand und dem projizierten BCS-Zustand auf denselben Twists.
* **Extrapolation** des Plateau-Mittels mit einem abfallenden, oszillierenden Untergrund. Das Kriterium ist ein Achsenabschnitt, der signifikant über null liegt, verglichen mit $4\Delta_d^2 \sim 10^{-3}$.

**Was daraus wurde:** Die ersten beiden Schritte haben wir danach am Xu-Punkt angewandt: Normalanteil abgezogen, über 10 Twists gemittelt, auf 12×12 und 16×8 ([ergebnisse_xu_punkt.md](ergebnisse_xu_punkt.md)). Das trennt gepaart und ungepaart deutlich. Die Hochrechnung über
mehrere Größen fehlt noch, ein Nachweis für das unendliche System ist es also nicht.

Für unseren Hg-Befund heißt das: Die bisherigen $P_d$-Messungen (12×6 bis 16×16, meist kanonisch) können ein Kondensat der Stärke $\Delta_d \approx 0.017$ weder nachweisen noch ausschließen. Der kanonische Ansatz enthält zudem keine Paarung im Startzustand; ein Kondensat müsste vollständig aus dem Propagator entstehen. Ein Widerspruch zu Xu et al. besteht deshalb nicht.

---

## 7. Anwendung: Roths Parameter

Gerechnet haben wir das für die Parameter von Roth et al. ($U = 4$, $t' = 0$, Dotierung $\approx 1/6$). Auf der geschlossenen Schale 12×12 APBC-x 58+58 ist der kanonische Normalzustand ein Metall ($\rho_T/D$ wie im freien Gas). Startet man vom kanonischen Optimum mit kleinem $\Delta_0$ und gibt alle Paarparameter frei, wird die Paarung abgebaut statt verstärkt: $\Delta_0$ geht von 0.020 auf 0.008 zurück (Mittel der letzten 30 von 150 Iterationen), das Propagator-$\Delta$ bleibt bei $-0.011$. Die Endauswertung (81 920 Samples) zeigt:

| Zustand | $E/N$ | $P_d(0,6)$ | $P_d(6,0)$ |
|---|---|---|---|
| kanonisch (ohne Paarung) | $-1.09476(17)$ / $-1.09488(19)$ | $1.3\cdot10^{-3}$ | $2\cdot10^{-5}$ |
| projizierte BCS, Paarung frei | $-1.09519(30)$ | $2.1\cdot10^{-3}$ | $0.9\cdot10^{-3}$ |

Die Energie unterscheidet sich nur um 0.0004 pro Platz ($\approx 1.3\sigma$), also nicht signifikant. Die leichte Erhöhung von $P_d$ entspricht ungefähr $\Phi^2$ der kleinen verbleibenden Paaramplitude ($\Phi \approx 0.03$ bei $\Delta_0 = 0.008$, siehe Tabelle in 3.2). Es gibt also keine Instabilität gegen Paarung. Die Restpaarung ist energetisch neutral, eine flache Richtung des Variationsproblems. Der Vergleichslauf mit eingefrorener Paarung im selben Ansatz gibt $-1.0940(2)$ und $-1.0943(2)$, also keinen klaren Gewinn durch Paarung. Ein Start mit großem $\Delta_0 = 0.2$ blieb bei $-0.97$ hängen und wurde verworfen.
