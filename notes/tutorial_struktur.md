# Von der Kristallstruktur zum Hubbard-Modell: DFT, Wannier-Funktionen und U

Erstes Glied der Kette „Struktur → $T_c$“ ([weg_hg1201_tc.md](weg_hg1201_tc.md)). Danach übernehmen [tutorial_vafqmc.md](tutorial_vafqmc.md) und
[tutorial_nqs.md](tutorial_nqs.md) (Steifigkeit) und [tutorial_dqmc.md](tutorial_dqmc.md) (Faktor $c$). Alle Eingaben liegen in `hg1201/`. Stand 22.12.2026.
Begriffe und Abkürzungen erklärt [grundbegriffe.md](grundbegriffe.md).

---

## 1. Wozu: von einem Kristall zu vier Zahlen

HgBa$_2$CuO$_{4+\delta}$ (Hg1201) hat acht Atome in der Elementarzelle und rund 250 Elektronen. Kein Verfahren behandelt sie alle mit der nötigen
Genauigkeit. Für die Supraleitung zählt aber fast nur eine Ebene aus Kupfer und Sauerstoff und dort ein einziges Band.

![Vom Kristall über die Kupferoxid-Ebene zum Modell](fig/struktur_kristall.png)

*Von links nach rechts wird vereinfacht. Links die Elementarzelle: Der zusätzliche Sauerstoff $\delta$ setzt sich in die Quecksilberebene und zieht von dort Elektronen aus der Kupferoxid-Ebene ab. In der Mitte diese Ebene. Rechts, was davon übrig bleibt: ein Platz pro Kupfer. Der Sauerstoff steckt dann nur noch in der Größe von $t$.*

Der Sauerstoff über dem Kupfer ist weiter weg als der in der Ebene (2.8 gegen 1.9 Å). Deshalb ist die Ebene elektronisch fast für sich. Das vollständige Modell mit allen Formelzeichen steht in [grundbegriffe.md](grundbegriffe.md), Abschnitt 2.

Dieses Tutorial führt von der gemessenen Struktur zu den Zahlen, die das Modell festlegen:

| Zahl | Bedeutung | unser Wert |
|---|---|---|
| $t$ | Hüpfen zum nächsten Kupfer; legt die Energieskala fest | 0.461 eV (5350 K) |
| $t'/t$ | Hüpfen über die Diagonale | −0.19 |
| $t''/t$ | Hüpfen zum übernächsten Kupfer entlang der Achse | +0.18 |
| $U/t$ | Kosten, wenn zwei Elektronen am selben Kupfer sitzen | 8 (eine **Wahl**, siehe Abschnitt 8) |

**Das Ergebnis vorweg:** Die drei Hüpfterme sind solide. $U$ ist das schwächste Glied der ganzen Kette.

---

## 2. Die Methoden von Grund auf

### 2.1 Dichtefunktionaltheorie (DFT)

DFT ersetzt das Problem vieler wechselwirkender Elektronen durch eines mit unabhängigen Elektronen in einem effektiven Potential, das von der
Elektronendichte abhängt. Dichte und Potential werden abwechselnd berechnet, bis sie zueinander passen (SCF-Rechnung). Eingabe ist nur die Struktur: welche
Atome, wo.

Das klingt wie ein Trick, hat aber eine feste Grundlage: Die Energie des Grundzustands hängt nur von der Elektronendichte ab (Hohenberg und Kohn 1964). Die Dichte ist eine Funktion von drei Koordinaten statt von rund 750 (drei pro Elektron). Der Preis: Den genauen Zusammenhang kennt niemand, man muss ihn nähern.

Genähert wird der sogenannte Austausch-Korrelations-Teil. Wir verwenden PBE, eine verbreitete Standardnäherung. Für stark korrelierte Elektronen ist das zu grob: DFT macht aus
den undotierten Kupraten Metalle statt Isolatoren. Deshalb nehmen wir aus der DFT nur die *Hüpfterme* und behandeln die starke Wechselwirkung getrennt.

### 2.2 Bänder

In einem Kristall hängt die Energie eines Elektrons von seinem Wellenvektor $k$ ab. Das ergibt die Bandstruktur. Einige Punkte haben Namen: Γ, X und M sind $(0,0)$, $(\pi,0)$ und $(\pi,\pi)$ in der Ebene. In Hg1201 schneidet nur ein Band die
Fermi-Energie deutlich: das antibindende Band aus dem Kupferorbital $d_{x^2-y^2}$ und den Sauerstofforbitalen dazwischen.

### 2.3 Wannier-Funktionen: vom Band zum Hüpfen

Ein Hubbard-Modell braucht keine Wellen, sondern ein Orbital pro Gitterplatz. Eine **Wannier-Funktion** ist genau das: eine Überlagerung der Zustände
eines Bandes, die um einen Platz herum möglichst eng konzentriert ist. Ihre Ausdehnung heißt *Spread*. Kleiner Spread bedeutet ein gut lokalisiertes Orbital.

Die Matrixelemente des Hamiltonoperators zwischen zwei solchen Orbitalen sind die Hüpfterme. Mit der Konvention $H=-\sum t_{ij}\,c_i^\dagger c_j$ ist

$$t=-H(1,0),\qquad t'=-H(1,1),\qquad t''=-H(2,0).$$

![Hüpfterme und Bänder von Hg1201](fig/struktur_baender.png)

*Links: die drei Hüpfterme auf dem Kupfergitter. Rechts: DFT-Bänder (grau), das Wannier-Band mit richtigem und falschem Fenster (Abschnitt 5) und das Band, das aus nur
drei Zahlen entsteht (gestrichelt).*

Die gestrichelte Kurve ist die eigentliche Rechtfertigung des Modells: Drei Zahlen geben das ganze Band mit höchstens 0.16 eV Fehler wieder, bei einer Bandbreite von 4 eV. Den Rest
machen längere Hüpfwege aus.

**Was die drei Zahlen bewirken.** $t$ legt fest, wie breit das Band ist. $t'$ und $t''$ ändern vor allem die *Form* der Fermi-Linie, also der Grenze zwischen besetzten und leeren Zuständen:

![Größe der Hüpfterme und Form der Fermi-Linie](fig/struktur_fermi.png)

*Links: Größe aller Hüpfterme gegen den Abstand; in Klammern, wie viele Plätze man in x und y weiterspringt. Die Skala ist logarithmisch. Rechts: Fermi-Linie bei Dotierung 1/8, wenn man einen Hüpfterm nach dem anderen dazunimmt.*

- **Links sieht man, warum drei Zahlen genügen:** Schon der vierte Term ist mehr als viermal kleiner als $t''$. Und das Hüpfen zur Nachbarebene ist 60-mal kleiner als $t$. Deshalb rechnen wir in zwei Dimensionen.
- **Rechts sieht man, warum man auf $t'$ und $t''$ nicht verzichten kann:** Mit $t$ allein ist die Linie fast eine Raute, mit allen drei Termen vier Bögen. An der Fermi-Linie entscheidet sich, welche Ordnung günstig ist. Der Xu-Punkt, an dem wir gepaarte Zustände finden, liegt zwischen beiden.

---

## 3. Warum ein einziges Band reicht, und wo das endet

Am Fermi-Niveau liegt bei Hg1201 fast nur dieses eine Band. Das nächste Orbital, das sich einmischen könnte, ist $d_{z^2}$ am Kupfer. Es liegt rund 2 eV tiefer und koppelt schwach.

Das ist nicht bei allen Kupraten so (Abschnitt 7). Und das Modell vergisst noch mehr: die Sauerstoffplätze einzeln, die Nachbarebenen, Gitterschwingungen und die Unordnung
durch die Dotierung.

---

## 4. Die Rechnung zum Nachmachen

Ein Skript rechnet die ganze Kette in ein frisches Verzeichnis:

```bash
bash hg1201/run_chain.sh data/tut_dft
```

Gebraucht werden die Umgebung `code/environment_dft.yml` (Quantum ESPRESSO, Wannier90) und vier Pseudopotentiale. Diese liegen nicht im Repository: PseudoDojo, normerhaltend,
skalar-relativistisch, v0.4, PBE, „standard“, UPF-Format, von [pseudo-dojo.org](https://www.pseudo-dojo.org), umbenannt in `Hg.upf`, `Ba.upf`, `Cu.upf`, `O.upf` und in `hg1201/pseudo/` abgelegt. Das
Skript prüft ihre Prüfsummen.

| Schritt | Programm | was geschieht | Zeit (i9, 6 Prozesse) |
|---|---|---|---|
| 1. SCF | `pw.x` | selbstkonsistente Elektronendichte, 12×12×5 $k$-Punkte, 90 Ry | 2.5 min |
| 2. Bänder | `pw.x`, `bands.x` | Energien entlang Γ–X–M–Γ–Z, zum Vergleichen | 5.5 min |
| 3. nscf | `pw.x` | alle 400 $k$-Punkte (10×10×4) und 50 Bänder für Wannier90 | 6.5 min |
| 4. Projektion | `pw2wannier90.x` | Überlapp mit dem gesuchten Orbital $d_{x^2-y^2}$ | 2 min |
| 5. Wannier | `wannier90.x` | die Wannier-Funktion und ihre Hüpfterme | 4 s |

Zusammen sind das 17 Minuten. Schritt 5 lässt sich danach für andere Fenster in Sekunden wiederholen.

Die Struktur ist die gemessene (Chmaissem et al. 1993): tetragonal, $a=3.8829$ Å, $c=9.5129$ Å. Wir verschieben keine Atome, und die Dotierung fehlt: Gerechnet wird der
stöchiometrische Kristall, die Löcher kommen erst im Modell über die Füllung hinein.

**Kontrolle:** Das Ergebnis steht in der letzten Zeile der Ausgabe.

```
label=chain  eps0=10.5186  t=0.4614  tp=-0.0876  tpp=0.0835  ...  tp/t=-0.1899  tpp/t=0.1810
```

Der Durchlauf vom 22.12. in einem leeren Verzeichnis trifft die Werte vom November in allen angegebenen Stellen. Auch die Fermi-Energie (10.4058 eV) und der Spread (4.294 Å$^2$)
sind dieselben.

---

## 5. Die Fensterwahl: welches Band ist das richtige?

Das gesuchte Band kreuzt andere Bänder. Wannier90 braucht deshalb zwei Energiefenster:

- **äußeres Fenster:** Aus diesen Zuständen darf das Band zusammengesetzt werden.
- **eingefrorenes Fenster:** Hier muss das Wannier-Band exakt auf dem DFT-Band liegen. Es umfasst den Bereich um die Fermi-Energie.

Hier kann man falsch abbiegen. In der Abbildung oben liegt das orange Band (äußeres Fenster ab −8 eV) am Punkt M bei 1.7 statt 2.1 eV: Es ist auf ein
anderes Band übergesprungen, sieht aber glatt und plausibel aus. Es gäbe $t'/t=-0.13$ statt $-0.19$.

**So findet man den richtigen Zweig:** Man prüft, welches DFT-Band an den wichtigen Punkten wirklich $d_{x^2-y^2}$-Charakter hat (`projwfc.x`). Am Punkt M hat das Band bei +2.11 eV 41 %
davon, das bei +1.76 eV gar nichts.

Ein Fensterscan (`hg1201/win_scan.sh`, Sekunden pro Fenster) zeigt, wie stabil das Ergebnis ist:

| Fenster (eV um $E_F$) | $t$ (eV) | $t'/t$ | $t''/t$ | Spread (Å$^2$) |
|---|---|---|---|---|
| **B:** außen [−3, 3], eingefroren [−0.45, 0.10] | **0.461** | **−0.190** | **0.181** | 4.29 |
| C: außen [−2.5, 2.5] | 0.461 | −0.190 | 0.181 | 4.31 |
| E: außen [−3, 3], eingefroren [−0.30, 0.05] | 0.464 | −0.186 | 0.179 | 3.97 |
| F: außen [−3, 4] | 0.461 | −0.191 | 0.181 | 4.28 |
| D: außen [−2.0, 2.2], zu eng | 0.441 | −0.231 | 0.173 | 5.41 |
| A: außen [−8, 3], falscher Zweig | 0.424 | −0.130 | 0.218 | 4.01 |

Die vier vernünftigen Fenster stimmen auf 1–3 % überein. **Der kleine Spread allein ist kein Gütezeichen:** Das falsche Fenster A hat einen kleineren als B.

---

## 6. Vergleich mit der Literatur

| Quelle | Verfahren | $t$ (eV) | $t'/t$ | $t''/t$ |
|---|---|---|---|---|
| **wir** | PBE | 0.461 | −0.19 | 0.18 |
| Hirayama et al. 2018 | GWA | 0.453 | −0.16 | 0.11 |
| Hirayama et al. 2018 | cGW-SIC | 0.461 | −0.26 | 0.16 |
| Ohgoe et al. 2020 | MACE | 0.509 | −0.25 | 0.15 |
| Morée et al. 2022, Schmid et al. 2023 | MACE | 0.544 | −0.20 | 0.08 |

Unsere Rechnung liegt mitten im Feld. Die Unterschiede kommen nicht aus der Wannier-Konstruktion, sondern aus der Behandlung der Korrelationen jenseits von PBE. Das ist die eigentliche
Unsicherheit: $t$ auf etwa 10–20 %, $t'/t$ zwischen −0.16 und −0.26, $t''/t$ um einen Faktor zwei.

---

## 7. Gegenprobe: warum La$_2$CuO$_4$ anders ist

La$_2$CuO$_4$ hat dieselben Kupfer-Sauerstoff-Ebenen, wird aber nur bei etwa 40 K supraleitend. Gemeint ist die dotierte Verbindung; die reine ist ein Isolator. Mit derselben Kette bekommen wir $t'/t\approx-0.06$ statt $-0.19$.

Den Grund zeigt ein Modell mit zwei Orbitalen, $d_{x^2-y^2}$ und $d_{z^2}$:

| | Abstand der Orbitale (eV) | Kopplung (eV) | $t'/t$ des reinen $d_{x^2-y^2}$ |
|---|---|---|---|
| Hg1201 | 1.8–2.2 | 0.08–0.10 | −0.15 bis −0.21 |
| La$_2$CuO$_4$ | 0.9–1.4 | 0.17–0.22 | −0.18 bis −0.20 |

Der Einfluss von $d_{z^2}$ geht etwa mit Kopplung² durch Abstand. Bei La$_2$CuO$_4$ ist der Abstand gut halb so groß und die Kopplung doppelt so stark, der Einfluss also rund achtmal größer.

Das reine Orbital ist in beiden Materialien praktisch gleich. In La$_2$CuO$_4$ mischt sich $d_{z^2}$ stark ein und drückt das effektive $t'$ (Mechanismus von Sakakibara et al. 2010).
Für La$_2$CuO$_4$ ist ein Modell mit einem Band also fragwürdig. Für Hg1201 ist es gut begründet, und das ist ein Grund, warum wir mit diesem Material arbeiten.

---

## 8. U: das schwächste Glied

### 8.1 Idee des cRPA

Zwei nackte Elektronen im selben Wannier-Orbital stoßen sich mit 13.5 eV ab, fast $30\,t$. Im Kristall schirmen die übrigen Elektronen das ab. **cRPA** (constrained random phase approximation) berechnet
diese Abschirmung. Man kann sich das wie eine Ladung in Wasser vorstellen: Die Umgebung ordnet sich um und schwächt die Abstoßung. Unser Hubbard-Modell enthält aber selbst schon Elektronen, die abschirmen. Rechnete man
ihren Beitrag vorab hinein, wäre er doppelt drin. Deshalb lässt cRPA genau dieses eine Band aus.

### 8.2 Unser Ergebnis

Gerechnet mit RESPACK, geprüft an dessen La$_2$CuO$_4$-Beispiel:

![U aus cRPA und Folgen für die Steifigkeit](fig/struktur_U.png)

*Links: $U$ und die Nachbarwechselwirkung $V_1$ gegen die Genauigkeit der Abschirmung. Rechts: Wie stark die Steifigkeit von $U$ abhängt.*

- **Die Nachbarterme sind konvergiert:** $V_1$ bis $V_4$ = 1.34 / 0.85 / 0.66 / 0.57 $t$. Sie sind nicht klein, im reinen Hubbard-Modell fehlen sie.
- **$U$ konvergiert nicht:** Es fällt von 8.8 auf 6.6 $t$, hochgerechnet auf 4.2–5.2 $t$.
- Der erste Wert, 8.8, hätte gut zur Literatur gepasst. **Ohne den Konvergenztest hätten wir ihn geglaubt.** Die Übereinstimmung war Zufall.

### 8.3 Warum wir trotzdem U = 8 nehmen

Einfaches cRPA schirmt bei einem Modell mit nur einem Band erfahrungsgemäß zu stark ab. Aufwendigere Verfahren, die das korrigieren, geben $U/t$ zwischen 7.4 und 9.5. $U=8$ liegt darin, und viele
Vergleichsrechnungen in der Literatur benutzen genau diesen Wert. Es bleibt eine Wahl und kein Ergebnis unserer Kette: Ab initio ist $U$ bei uns nur auf etwa 4–9.5 $t$ eingegrenzt.

---

## 9. Was die Unsicherheiten für $\rho$ und $T_c$ bedeuten

Auf 12×6 (antiperiodisch in x, 30+30) haben wir die Steifigkeit mit veränderten Parametern gerechnet (NQS, Hg-Parameter, $\rho=0.124(4)$ bei $U=8$; ein zweiter, länger trainierter Lauf gab 0.121(3), der Wert in den anderen Texten):

| Änderung | $\rho$ | relativ |
|---|---|---|
| $U=6$ statt 8 | 0.156(3) | +27 % |
| $U=10$ statt 8 | 0.102(4) | −17 % |
| $t''/t=0.08$ statt 0.18 | 0.103(3) | −16 % |
| Nachbarterme $V_n$ dazu | | +9 % bis +19 % |

- **Jedes $t$ mehr in $U$ senkt $\rho$ um etwa 11 %.** Ein kleineres $U$, wie es unser cRPA nahelegt, würde $\rho$ also *vergrößern* und die Kette weiter vom Experiment entfernen.
- $t$ geht zusätzlich direkt in $T_c=c\,\rho\,t$ ein, mit 10–20 %.
- Zum Vergleich: Ob der Zustand homogen ist oder Streifen hat, ändert $\rho$ am Xu-Punkt um den Faktor drei ([ergebnisse_xu_punkt.md](ergebnisse_xu_punkt.md)). Die Wahl der Modellparameter ist
  wichtig, aber die Frage nach dem richtigen Grundzustand wiegt schwerer. Allerdings hängen beide zusammen: $t'$, $t''$ und $U$ entscheiden mit, welcher Zustand gewinnt.

Diese Zahlen sind Drude-Gewichte auf einem kleinen Cluster. Die *relativen* Änderungen sind belastbarer als die Werte selbst.

---

## 10. Fallstricke

| Symptom | Ursache | Abhilfe |
|---|---|---|
| Wannier-Band sieht glatt aus, liegt aber am falschen DFT-Band | äußeres Fenster zu weit | Orbitalcharakter prüfen (`projwfc.x`), Bänder übereinanderlegen |
| großer Spread, wellige Bänder | äußeres Fenster zu eng | Fenster erweitern, Scan machen |
| $t'$ hat das falsche Vorzeichen | Konventionen verschieden: Wannier90 gibt $H(R)$, das Modell nutzt $t=-H$ | immer angeben; `hr_params.py` legt es fest |
| nscf-Rechnung konvergiert nicht (La$_2$CuO$_4$) | leere 4f-Bänder | `diagonalization = 'cg'` |
| cRPA: Orbital schlecht lokalisiert, nacktes $U$ nur 5.5 eV | Startfunktion zu schmal (0.2 statt 0.6 bohr) | Spread mit Wannier90 vergleichen |
| cRPA: $U$ passt auf Anhieb zur Literatur | nicht konvergiert | Abschneideenergie und Bandzahl variieren |

---

## 11. Was in die Kette eingeht, und was offen ist

- **Eingegangen:** $t=0.461$ eV, $t'/t=-0.19$, $t''/t=0.18$ aus eigener Rechnung; $U=8$ als Wahl; Füllung nahe optimal.
- **Nicht im Modell:** Nachbarterme $V_n$, zweites Orbital, Sauerstoffplätze, Phononen, Unordnung.
- **Offen:** ein ab initio $U$ für das Einbandmodell, das wir selbst bestimmen können. Das bräuchte die Korrekturen der MACE-Verfahren.
- **Zum Xu-Punkt:** Die Rechnungen dort benutzen $t'=-0.2$, $t''=0$. $t'$ ist fast gleich, aber $t''$ fehlt, und damit ist die Fermi-Linie eine andere: Auf der Diagonalen liegt sie bei 0.434 statt 0.378 $\pi/a$. ARPES misst an Hg1201 0.374(6) (Lee et al. 2006); unsere Hüpfterme treffen das, der Xu-Punkt nicht. Wie viel $t''$ bei der Steifigkeit ausmacht, zeigt die Tabelle in Abschnitt 9.

---

## Anhang: Dateien

| Datei | Zweck |
|---|---|
| `hg1201/run_chain.sh` | die ganze Kette in einem Lauf |
| `hg1201/scf.in`, `bands.in`, `w1/`, `scan_*/` | Eingaben der einzelnen Schritte |
| `hg1201/win_scan.sh`, `hr_params.py`, `hr_params.jsonl` | Fensterscan, Hüpfterme auslesen, alle Ergebnisse |
| `hg1201/crpa/` | Eingaben und Skripte für RESPACK (eigene Umgebung mit QE 6.6) |
| `hg1201/README.md` | ausführliches Protokoll, auch zu La$_2$CuO$_4$ |
| `code/fig_struktur.py`, `fig_kristall.py` | Abbildungen; die DFT-Bänder dafür liegen in `code/ref/struktur_baender.json` |

## Quellen

Vollständige Angaben mit DOI: [literatur.md](literatur.md).

- Struktur: Chmaissem et al., Physica C 212, 259 (1993). Pseudopotentiale: PseudoDojo.
- DFT: Hohenberg und Kohn, Phys. Rev. 136, B864 (1964); PBE: Perdew, Burke, Ernzerhof (1996).
- Hirayama, Yamaji, Misawa, Imada, arXiv:1708.07498 (2018); Ohgoe et al. 2020; Morée et al. 2022; Schmid et al. 2023: ab initio Modelle.
- Sakakibara et al., PRL 105, 057003 (2010): Rolle von $d_{z^2}$.
- Software: Quantum ESPRESSO, Wannier90, RESPACK.
