# Von der Steifigkeit zu $T_c$ bei d-Wellen-Paarung: der Faktor $c_d$

Letztes Glied der Kette „Struktur → $T_c$“ ([weg_hg1201_tc.md](weg_hg1201_tc.md)). Setzt voraus, was Steifigkeit ist ([tutorial_steifigkeit.md](tutorial_steifigkeit.md)); den einfacheren Fall der s-Welle behandelt
[tutorial_dqmc.md](tutorial_dqmc.md). Stand 22.12.2026.
Begriffe und Abkürzungen erklärt [grundbegriffe.md](grundbegriffe.md).

---

## 1. Die Frage

Aus dem Grundzustand kennen wir die Steifigkeit $\rho(0)$. Gesucht ist die Temperatur, bei der die Supraleitung verschwindet:

$$T_c=c_d\cdot\rho(0)\cdot t .$$

Für s-Wellen-Paarung ist der Faktor 0.9, das haben wir exakt gerechnet. Kuprate paaren in der d-Welle. Dort ist er kleiner, und **er ist keine Konstante**: Er hängt davon ab, wie groß die Lücke im Vergleich zur Steifigkeit ist.

Direkt im Hubbard-Modell können wir ihn nicht berechnen. DQMC scheitert bei $U>0$ am Vorzeichen, und auf unseren Clustern sind die Energieniveaus weiter auseinander als die Lücke groß ist. Deshalb verwenden wir ein vereinfachtes Modell.

---

## 2. Zwei Wege, einen Supraleiter zu zerstören

**1. Aufgebrochene Paare (Quasiteilchen).** In der d-Welle verschwindet die Lücke in vier Richtungen, den *Knoten*. Dort kostet es fast keine Energie, ein Paar aufzubrechen. Schon bei kleiner Temperatur gibt es ungepaarte Elektronen, die *Quasiteilchen*, und die Steifigkeit fällt **linear** ab. Bei der s-Welle ist die Lücke überall
offen; dort passiert bei tiefen Temperaturen fast nichts.

![Lücke entlang der Fermi-Linie bei s- und d-Welle](fig/gb_luecke.png){width=88%}

*Links: die Fermi-Linie von Hg1201, die Grenze zwischen besetzten und leeren Wellenvektoren. Liniendicke: Größe der Lücke. Farbe: Vorzeichen der Paar-Wellenfunktion. Kreise: die vier Knoten. Rechts: die Lücke entlang eines Viertels der Linie. Wo die Kurve unter der gepunkteten Linie liegt,
reicht die Wärmeenergie bei 97 K, um Paare aufzubrechen. Bei tieferer Temperatur sinkt diese Linie, und der Bereich um die Knoten schrumpft im gleichen Verhältnis. Deshalb ist der Abfall der Steifigkeit linear.*

**2. Wirbel.** Die Phase der Paare kann sich um einen Punkt herumwinden. Solche Wirbel kosten umso mehr Energie, je steifer der Supraleiter ist. Unterhalb der Temperatur $T_c$ treten sie nur in gebundenen Paaren auf, darüber frei, und dann ist die Phase ungeordnet. Der Übergang (Kosterlitz–Thouless) liegt dort, wo die Steifigkeit auf
$2T/\pi$ gefallen ist. Ein Bild und die kurze Herleitung stehen in [tutorial_dqmc.md](tutorial_dqmc.md), Abschnitt 3.

Bei der s-Welle zählt fast nur der zweite Weg. Bei der d-Welle arbeiten beide zusammen: Die Quasiteilchen machen den Supraleiter weicher, und dadurch haben die Wirbel leichteres Spiel.

---

## 3. Das Modell

| Zutat | Annahme | woher |
|---|---|---|
| Elektronen | freie Elektronen mit verkleinertem Hüpfen $t_{\rm eff}$ | so gewählt, dass $\rho(0)$ stimmt |
| Band | Form von Hg1201 ($t'/t$, $t''/t$), Füllung 0.86 | [tutorial_struktur.md](tutorial_struktur.md) |
| Lücke | d-Welle, größte Lücke $\Delta_0=39$ meV $=0.085\,t$, **bis $T_c$ unverändert** | gemessen (ARPES, Vishik et al. 2014) |
| Phase | Wirbel nach Kosterlitz und Thouless | Energie eines Wirbelkerns so geeicht, dass eine konstante Steifigkeit den bekannten XY-Wert 0.893 ergibt |

**Warum „verkleinertes Hüpfen“?** Freie Elektronen wären viel zu steif: 0.25 $t$ statt der gemessenen 0.042 $t$. Die Abstoßung macht die Elektronen träge. Das Modell steckt diese Trägheit in ein einziges kleineres Hüpfen, hier 0.170 $t$. Die Lücke bleibt dabei, wie sie gemessen ist.

Gerechnet wird in zwei Schritten:

1. **Quasiteilchen:** Die Steifigkeit $\rho_b(T)$ mit thermisch aufgebrochenen Paaren folgt direkt aus dem Band und der Lücke.
2. **Wirbel:** Mit $\rho_b(T)$ als Startwert berechnet man, wie Wirbelpaare auf immer größeren Längen die Steifigkeit weiter abschwächen (Renormierung):

$$\frac{dK}{dl}=-4\pi^3K^2y^2,\qquad \frac{dy}{dl}=(2-\pi K)\,y,\qquad K=\rho/T .$$

Dabei ist $l$ der Logarithmus der Länge und $y$ ein Maß dafür, wie häufig Wirbel sind.

**So liest man $T_c$ ab.** Das Bild zeigt beide Schritte für die gemessene Steifigkeit von Hg1201 bei optimaler Dotierung ($\rho=0.042\,t$, das sind 225 K, Lücke 39 meV):

![Steifigkeit gegen Temperatur mit dem Sprung bei Tc, und Steifigkeit gegen die Größe der Wirbelpaare](fig/dwelle_sprung.png)

*Links: Steifigkeit gegen Temperatur, gestrichelt nur mit aufgebrochenen Paaren (Schritt 1), durchgezogen mit Wirbeln (Schritt 2). Rechts: was Schritt 2 tut. Man nimmt nach und nach größere Wirbelpaare hinzu und verfolgt die Steifigkeit, einmal knapp unter und einmal knapp über $T_c$.*

- **Bis etwa 80 K** spielen Wirbel keine Rolle. Die Steifigkeit fällt nur, weil Paare aufbrechen.
- **Darüber** drücken Wirbelpaare sie zusätzlich. Bei 107 K wäre ohne sie noch 53 % der Steifigkeit übrig, mit ihnen sind es 30 %. Genau dort liegt die Gerade $2T/\pi$.
- **Dann springt sie auf null.** Weniger als $2T/\pi$ gibt es nicht: Ist der Supraleiter weicher, lösen sich die Wirbelpaare auf, und mit ihnen verschwindet der Gleichtakt der Paare. Ohne Wirbel läge der Schnittpunkt erst bei 143 K.

Rechts sieht man, warum es ein Sprung ist und kein sanftes Auslaufen. Knapp unter $T_c$ schwächen nur kleine Wirbelpaare die Steifigkeit, größere kommen kaum vor, und sie bleibt bei 0.42 stehen. Nur 6 % wärmer hört das Abschwächen nicht mehr auf: Je weicher das
System auf einer Länge ist, desto mehr Wirbel gibt es auf der nächsten. Auf der Länge eines einzelnen Wirbelkerns sind beide Kurven noch fast gleich, erst mit wachsender Länge laufen sie auseinander. Deshalb kann man $T_c$ nicht an einem kleinen Ausschnitt ablesen.

---

## 4. Nachrechnen

Ein Aufruf mit Steifigkeit (und auf Wunsch Lücke) in Einheiten von $t$, Dauer etwa eine halbe Minute:

```bash
python code/kt_rg_qp.py --rho 0.042
```
```
rho = 0.042 t, Delta0 = 0.0846 t -> t_eff = 0.170 t, Delta0/t_eff = 0.50
c_d = 0.477  (quasiparticles only, no vortices: 0.634;  s wave / XY: 0.893)
T_c = 0.0200 t = 107 K   2 Delta0/T_c = 8.5
```

Das ist die *gemessene* Steifigkeit von Hg1201 bei optimaler Dotierung. Herauskommen 107 K, gemessen sind 97 K. Mit `--gap` ändert man die Lücke, mit `--kappa_scale` die Energie der Wirbelkerne, mit `--n --tp --tpp` das Band.

---

## 5. Ergebnis

![Mechanismus und Ergebnis](fig/dwelle.png)

*Links: Steifigkeit gegen Temperatur für drei Verhältnisse von Lücke zu Hüpfen. Gestrichelt: nur Quasiteilchen. Durchgezogen: mit Wirbeln; der Punkt auf der Geraden $2T/\pi$ ist der Übergang. Rauten: unabhängiges Monte Carlo der Phasen für den orangen Fall. Es schneidet die Gerade an derselben Stelle.
Weil sein Gitter endlich ist, läuft es darüber sanft aus, statt zu springen. Rechts: $T_c$ gegen Steifigkeit bei der gemessenen Lücke; der Streifen zeigt den Einfluss der Annahmen (Abschnitt 6).*

| Zustand | $\rho/t$ | $\Delta_0/t_{\rm eff}$ | nur Quasiteilchen | $c_d$ | $T_c$ |
|---|---|---|---|---|---|
| Xu-Punkt, Streifen mit Paarung | 0.021 | 0.95 | 0.87 | **0.61** | ~70 K |
| Hg1201 gemessen, unterdotiert | 0.036 | 0.58 | 0.68 | **0.51** | ~100 K (gemessen 74 K) |
| Hg1201 gemessen, optimal | 0.042 | 0.50 | 0.63 | **0.48** | ~107 K (gemessen 97 K) |
| Xu-Punkt, homogen gepaart | 0.061 | 0.35 | 0.53 | **0.41** | ~130 K |
| Hg-Parameter, homogen | 0.12 | 0.18 | 0.36 | **0.28** | ~180 K |

(„Nur Quasiteilchen“ ist der Wert, den $c_d$ hätte, wenn es keine Wirbel gäbe.)

**Was man daran lernt:**

- **Kleine Steifigkeit, großes $c_d$.** Ist der Supraleiter weich, verliert er die Phase, bevor viele Paare aufbrechen. Dann nähert er sich dem s-Wellen-Verhalten.
- **$T_c$ hängt deshalb nur schwach von $\rho$ ab.** Dreimal so viel Steifigkeit gibt nur knapp doppelt so viel $T_c$. Wer allein auf $T_c$ schaut, unterschätzt, wie weit zwei Zustände auseinanderliegen. Die Steifigkeit ist der schärfere Vergleich.
- **Auch die Lücke zählt.** Bei fester Steifigkeit hebt eine größere Lücke $T_c$, weil weniger Paare aufbrechen.

---

## 6. Wie verlässlich ist das?

**Kontrolle 1: eine unabhängige Rechnung.** Statt der Renormierungsformeln kann man die Phase als klassisches Feld auf einem Gitter simulieren, mit den Elektronen exakt darin (`code/dwave_block_mc.py`, bis 48×48). Bei $\Delta_0/t_{\rm eff}=0.2$ gibt das $c_d=0.30$, genau wie der schnelle Weg.

**Kontrolle 2: das Experiment.** Mit gemessener Steifigkeit *und* gemessener Lücke kommt $T_c$ um 10–30 % zu hoch heraus. Das ist ein echter Test, denn kein Parameter ist an $T_c$ angepasst. Er prüft aber nur dieses letzte Glied, nicht unsere berechneten Steifigkeiten. Und weil beide Punkte zu hoch liegen, ist es eine Tendenz und kein Zufallsfehler.

**Kontrolle 3: die Annahmen ändern.**

| Änderung | Streifen (0.021) | gemessen (0.036) | homogen (0.061) |
|---|---|---|---|
| Standard | 69 K | 98 K | 130 K |
| Lücke 30 statt 39 meV | 63 K | 88 K | 115 K |
| Lücke 50 meV | 74 K | 107 K | 146 K |
| Band des Xu-Punkts statt Hg1201 | 68 K | 95 K | 126 K |
| Wirbelkerne 40 % billiger | 54 K | 80 K | 110 K |
| Wirbelkerne 50 % teurer | 80 K | 111 K | 146 K |

Am meisten zählt die Energie der Wirbelkerne, und gerade die ist nur vom XY-Modell übernommen. Billigere Kerne brächten das Modell näher ans Experiment. Insgesamt liegt die Unsicherheit bei etwa ±20 %. **Die Reihenfolge der Zustände ändert sich nie.**

**Was das Modell weglässt:**

- Die Lücke bleibt bis $T_c$ gleich groß. In Wirklichkeit wird sie kleiner, das würde $T_c$ senken.
- Quasiteilchen tragen ihre volle Ladung zum Strom bei. In Kupraten ist ihr Beitrag vermutlich kleiner, das würde $T_c$ heben.
- Beide Zustände bekommen dieselbe gemessene Lücke, nicht ihre eigene. Nähme man die Lückenparameter der Wellenfunktionen wörtlich (0.24 $t$ homogen, 0.10 $t$ Streifen), kämen rund 200 K und 72 K heraus. Diese Parameter sind aber keine gemessenen Anregungslücken.
  (Achtung bei Zahlen aus VAFQMC: Dessen $\Delta_0$ ist ein *Viertel* der größten Lücke, hier ist $\Delta_0$ die größte Lücke selbst.)
- Es kennt keine Streifen: Steifigkeit und Lücke sind überall gleich.
- Die Kopplung zwischen den Ebenen fehlt; sie hebt $T_c$ um höchstens etwa 10 %.

---

## 7. Fallstricke

| Was geschah | Warum | Was half |
|---|---|---|
| $c=0.9$ für Kuprate verwendet | Wert der s-Welle | $c_d$ aus $\rho$ und Lücke bestimmen |
| festes $c_d=0.3$ für alle Zustände | gilt nur bei $\rho\approx0.11$ | mit der jeweiligen Steifigkeit rechnen |
| Phase auf *jedem* Gitterplatz simuliert: sofort ungeordnet | ein einzelner Phasensprung kostet kaum Energie; die Phase lebt erst auf der Größe eines Paars | Blöcke von etwa 4×4 Plätzen |
| $c_d$ sprang bei einem einzelnen Wert (0.48 statt 0.46) | $\rho(0)$ genau bei $T=0$ berechnet; ein Gitterpunkt lag auf einem Knoten | aus dem Grenzwert $T\to0$ bestimmen |
| Übergang nur aus dem Schnitt von $\rho_b(T)$ mit $2T/\pi$ | Wirbel vergessen, $c_d$ 25–40 % zu groß | Renormierung mitrechnen |

---

## 8. Was in die Kette eingeht, und was offen ist

- **Eingegangen:** die Spalte $c_d$ in allen $T_c$-Tabellen des Projekts, mit etwa ±20 % Unsicherheit und der Tendenz, zu hoch zu liegen.
- **Offen:** $c_d$ mit der *berechneten* Lücke des jeweiligen Zustands; ein Modell für gestreifte Supraleiter; die Energie der Wirbelkerne aus dem Hubbard-Modell statt aus dem XY-Modell.

---

## Anhang: Dateien

| Datei | Zweck |
|---|---|
| `code/kt_rg_qp.py` | das Modell: Quasiteilchen und Renormierung |
| `code/dwave_block_mc.py` | unabhängige Kontrolle durch Monte Carlo der Phasen (Tage auf dem i9; Ergebnisse in `code/ref/dwave_mc.json`) |
| `code/fig_dwelle.py` | beide Abbildungen; die langsamen Zahlen liegen in `code/ref/dwelle_fig.json` |

## Quellen

Vollständige Angaben mit DOI: [literatur.md](literatur.md).

- Phase und Quasiteilchen zusammen: Eckl et al. (2002), Mayr et al. (2005), Zhong et al. (2011). Abbau durch Knoten: Lee und Wen (1997).
- Übergang: Kosterlitz und Thouless (1973), Nelson und Kosterlitz (1977). XY-Modell: Hasenbusch (2005).
- Lücke: Vishik et al. (2014). Eindringtiefen: Mounce et al. (2013), Panagopoulos et al. (1999, 2003), van Heumen et al. (2007).
