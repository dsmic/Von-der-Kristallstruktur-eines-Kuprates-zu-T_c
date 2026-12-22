# VAFQMC für das Hubbard-Modell: Anwendung im Projekt

Teil der Kette „Struktur → $T_c$“ ([weg_hg1201_tc.md](weg_hg1201_tc.md)). Geschwister: [tutorial_nqs.md](tutorial_nqs.md); was die
Steifigkeit bedeutet, erklärt [tutorial_steifigkeit.md](tutorial_steifigkeit.md); setzt das Schalen-Tutorial
([tutorial_schaleneffekt.md](tutorial_schaleneffekt.md)) voraus. Optionen und Implementierung erklären die Kopfkommentare der
Skripte in `code/` (bzw. `vafqmc/`); hier geht es um die Anwendung. Stand 22.12.2026.
Begriffe und Abkürzungen erklärt [grundbegriffe.md](grundbegriffe.md).

---

## 1. Wozu VAFQMC in der Kette

Die Kette braucht für ein gegebenes Einband-Hubbard-Modell ($U$, $t'$, $t''$, Dotierung) den Grundzustand und daraus drei Größen:
die Energie (welche Phase gewinnt), Paarkorrelationen (ist der Zustand supraleitend) und die Phasensteifigkeit (wie groß ist
$\rho_s$, und damit $T_c \approx c\,\rho_s\,t$).

Das neuronale Netz (NQS, Transformer-Backflow, [tutorial_nqs.md](tutorial_nqs.md)) ist sehr flexibel, legt aber über seinen Paar-Ansatz eine Struktur fest.
VAFQMC ergänzt es mit einem *physikalisch gebauten* Ansatz: Er enthält Paarung, Antiferromagnetismus und Streifen nur, wenn
man sie zulässt, man kann also gezielt „mit gegen ohne“ vergleichen. Er hat nur rund 15 Parameter, ist schnell, rein variationell,
und seine Messgrößen sind echte Erwartungswerte $\langle\Psi|O|\Psi\rangle$.

---

## 2. VAFQMC von Grund auf

### 2.1 Projektion in imaginärer Zeit

Der Startzustand ist einfach: eine **Slater-Determinante**, also Elektronen, die unabhängig voneinander die tiefsten Einteilchenzustände
besetzen, oder ein **BCS-Zustand**, in dem sie zusätzlich Paare bilden. Beiden fehlt, dass sich die Elektronen wegen $U$ gegenseitig
ausweichen. Der Operator $e^{-\tau H}$ holt das nach. Er wirkt wie ein Filter: Er schwächt jeden Anteil umso stärker, je höher dessen Energie ist.

Für einen Startzustand $|\Phi\rangle$ mit Überlapp zum Grundzustand gilt $e^{-\tau H}|\Phi\rangle \to |\Psi_0\rangle$ für
$\tau\to\infty$: Angeregte Anteile fallen mit $e^{-\tau(E_n-E_0)}$ ab. Praktisch zerlegt man $\tau$ in Schritte $\Delta\tau$ und
trennt kinetischen und Wechselwirkungsteil (Trotter):

$$e^{-\tau H} \approx \prod_{l} e^{-\Delta\tau\, K}\, e^{-\Delta\tau\, U\sum_i n_{i\uparrow}n_{i\downarrow}} .$$

$e^{-\Delta\tau K}$ ist ein Einteilchen-Operator: Er bildet eine Slater-Determinante wieder auf eine Slater-Determinante ab. Das
Problem ist der Wechselwirkungsfaktor.

**Wie schnell der Filter wirkt**, zeigt ein exakt lösbares Beispiel: acht Plätze (4×2, periodisch), 3+3 Elektronen, $U=8$, Start mit unabhängigen Elektronen.

| Dauer $\tau$ | Energie | Anteil des Gewinns | Doppelbesetzung pro Platz |
|---|---|---|---|
| 0 | −7.000 | 0 % | 0.141 |
| 0.10 | −10.211 | 88.5 % | 0.071 |
| 0.25 | −10.600 | 99.2 % | 0.050 |
| 0.50 | −10.625 | > 99.9 % | 0.045 |
| exakt | −10.627 | 100 % | 0.045 |

Der teuerste Fehler, zwei Elektronen auf einem Platz, verschwindet zuerst und sehr schnell. Eine kurze Projektion bringt deshalb schon viel. Langsam
sind die Anteile mit kleiner Energiedifferenz, also gerade die Konkurrenz ähnlicher Phasen.

![Projektion und Schichten](fig/vafqmc_projektion.png)

*Acht Plätze, exakt gerechnet. Links: der Filter ohne Zerlegung. Rechts: dieselbe Aufgabe in Schichten zerlegt (Abschnitt 2.3).
Nachrechnen: `python code/tut_klein.py`, Abbildung mit `--fig`.*

### 2.2 Hubbard–Stratonovich: Wechselwirkung als Summe über Felder

Der Wechselwirkungsfaktor hängt davon ab, ob *beide* Spins am selben Platz sind. Damit koppelt er die Elektronen aneinander. Der Trick:
Man ersetzt die Kopplung durch ein Zufallsfeld, das an jedem Platz „auf“ oder „ab“ zeigt. In jedem festen Feld bewegen sich die Elektronen
unabhängig voneinander. Mittelt man über beide Feldrichtungen, kommt die Abstoßung exakt wieder heraus. Für $U>0$ gilt die diskrete (Ising-)Zerlegung

$$e^{-\Delta\tau U n_{\uparrow}n_{\downarrow}} = \tfrac12 e^{-\Delta\tau U(n_\uparrow+n_\downarrow)/2}\sum_{s=\pm1} e^{\lambda s\,(n_\uparrow-n_\downarrow)},\qquad \cosh\lambda=e^{\Delta\tau U/2}.$$

Probe für einen Platz mit $U=8$, $\Delta\tau=0.125$ (also $\cosh\lambda=e^{0.5}$, $\lambda=1.085$):

| Platz | rechte Seite | linke Seite |
|---|---|---|
| leer | 1 | 1 |
| ein Elektron | $e^{-0.5}\cosh\lambda=1$ | 1 |
| beide Spins | $e^{-1}\cdot1=0.368$ | $e^{-\Delta\tau U}=0.368$ |

Beim einzelnen Elektron hebt sich das Feld im Mittel genau heraus. Bei zweien heben sich die Wirkungen auf beide Spins schon in jedem einzelnen Feld auf, und
nur der Vorfaktor bleibt: Das ist die Strafe für Doppelbesetzung.

Für jede Konfiguration $x=\{s_{l,i}\}$ der Hilfsfelder ist der ganze Propagator ein Produkt aus Einteilchen-Operatoren, also
wieder Slater-Determinante → Slater-Determinante. Der korrelierte Zustand ist eine **Summe sehr vieler Slater-Determinanten**,
eine pro Feldkonfiguration. Das ist der Kern aller Hilfsfeld-Methoden (AFQMC, DQMC).

### 2.3 Von AFQMC zu VAFQMC

AFQMC projiziert lange (großes $\tau$) und sampelt die Felder. Bei Dotierung haben die Beiträge verschiedener Felder verschiedene
Vorzeichen bzw. Phasen; das Vorzeichenproblem wächst exponentiell mit $\tau$ und Systemgröße und wird mit Näherungen gebändigt
(constrained path).

VAFQMC (Sorella, arXiv:2101.07045) geht den anderen Weg: Es projiziert **kurz** (bei uns $n=4$ Schichten, Gesamtzeit
$\tau = 0.5$) und macht alles, was im Propagator steht, zu **Variationsparametern**: die Hüpfamplituden des Einteilchenteils
($t$, $t'$, $t''$, ein AF-Feld, $\mu$, eine Paarungsamplitude), die Verteilung der Zeitschritte und die Stärke der Feldkopplung
$\lambda$ (Faktor $c$). Das Ergebnis ist eine **Wellenfunktion**: eine gewichtete Überlagerung von Slater- (bzw. BCS-)Zuständen,
die sich mit wenigen Parametern weit von einer Einzeldeterminante entfernen kann. Optimiert wird sie variationell; die Energie ist
eine obere Schranke.

**Was das freie Einstellen bringt**, zeigt noch einmal das Beispiel mit acht Plätzen (Abbildung in 2.1, rechts). Jede Schicht hat nur zwei Zahlen: wie
lange das Hüpfen wirkt und wie lange die Wechselwirkung.

| Schichten | gleich lange Schritte, $\tau=0.5$ | frei eingestellt | Anteil des Gewinns |
|---|---|---|---|
| 1 | −7.369 | −10.602 | 99.3 % |
| 2 | −8.610 | −10.621 | 99.8 % |
| 4 | −9.855 | −10.6265 | > 99.9 % |

Mit gleich langen Schritten erreicht eine Schicht nur 10 % des Gewinns, mit zwei optimierten Zahlen fast alles. So leicht ist es nur auf diesem
winzigen Cluster: Auf 12×12 bleiben 1.3 % Abstand zur besten bekannten Energie. Außerdem teilen sich unsere vier Schichten dort die
meisten Parameter.

![Schema der VAFQMC-Wellenfunktion](fig/vafqmc_schema.png)

*Bra und Ket sind derselbe Zustand, aber mit unabhängigen Feldern $x'$ und $x$. Jede Schicht: ein Einteilchen-Propagator mit
variationellem $h$, dann ein Feldfaktor. Rechts und links der Mean-Field-Startzustand $|\Phi_{MF}\rangle$ (Slater oder BCS), dessen
Orbitale aus einem eigenen variationellen Mean-Field-Hamiltonoperator kommen.*

### 2.4 Wie man damit rechnet

Weil $\Psi=\sum_x|\Psi(x)\rangle$, ist

$$E = \frac{\sum_{x',x}\langle\Psi(x')|H|\Psi(x)\rangle}{\sum_{x',x}\langle\Psi(x')|\Psi(x)\rangle}
     = \frac{\big\langle E_L\, s\big\rangle}{\langle s\rangle},\qquad
     E_L=\frac{\langle\Psi(x')|H|\Psi(x)\rangle}{\langle\Psi(x')|\Psi(x)\rangle}.$$

Man sampelt Feldpaare $(x',x)$ mit Gewicht $|\langle\Psi(x')|\Psi(x)\rangle|$ (Metropolis, Einzelflips), $s$ ist die Phase des
Überlapps. $E_L$ und alle Ein- und Zweiteilchen-Korrelationen folgen aus der gemischten Greensfunktion $G = R(L^\dagger R)^{-1}L^\dagger$
und dem Wick-Theorem. Wichtig: Weil Bra und Ket dieselbe Wellenfunktion sind, ist das ein **echter Erwartungswert**
$\langle\Psi|O|\Psi\rangle$, anders als die gemischten Schätzer der Projektions-AFQMC. Das gilt für jede Observable, auch für
$P_d$ und Steifigkeiten.

### 2.5 Optimierung

Gradienten der Energie nach den Parametern entstehen aus denselben Samples (Reweighting-Form). Die Schritte macht die
stochastische Rekonfiguration (SR, natürlicher Gradient mit der Metrik der Wellenfunktion). Mit nur ~15 Parametern ist SR billig;
pro Iteration werden einige tausend Samples verwendet.

### 2.6 Das Vorzeichen

Jedes Feldpaar trägt einen Beitrag mit Vorzeichen bei. Man misst also eine Differenz: viel Positives minus fast ebenso viel Negatives. Sind es 52 % positive und
48 % negative Beiträge, bleibt $\langle s\rangle=0.04$ übrig; 96 % der Rechnung heben sich weg, das Rauschen bleibt aber.

$\langle s\rangle$ ist der Mittelwert der Phase. Bei gleicher Behandlung beider Spins und reeller Wellenfunktion ist der Überlapp
für den kanonischen Ansatz fast immer positiv ($\langle s\rangle \approx 0.5$–$1$ bei $U=8$). Für gepaarte Zustände (Spin auf und ab
über die Paarung gekoppelt) und mit Twist wird die Phase der Überlapps breit verteilt: Bei $U=8$, Dotierung 1/8 auf 12×12 fällt
$\langle s\rangle$ auf 0.04–0.08. Der statistische Fehler wächst wie $1/\langle s\rangle$, die Kosten wie $1/\langle s\rangle^2$.
Das ist die wichtigste praktische Grenze (Abschnitt 8).

### 2.7 Einordnung

| | Stärken | Grenzen |
|---|---|---|
| **VAFQMC** | wenige, physikalische Parameter; Ansätze mit/ohne Paarung bzw. Streifen direkt vergleichbar; echte Erwartungswerte; schnell | kurze Projektion begrenzt die Genauigkeit (12×12, $U=8$: kanonisch 1.3 % über Rendes Pfaffian-NQS); Vorzeichen bei Paarung |
| NQS ([tutorial_nqs.md](tutorial_nqs.md)) | sehr flexibel, kein Vorzeichenproblem; mit großem Aufwand beste Energien (Rende et al.) | Paarstruktur im Ansatz, teuer, Training heikel; *unser* NQS liegt ab 8×6 bei $U=8$ über VAFQMC |
| DQMC | exakt bei endlicher $T$ | Vorzeichenproblem: bei Dotierung nur hohe $T$ |
| DMRG | quasi-exakt auf schmalen Zylindern | Breite ≤ 6–8, Zylinder statt Torus |

---

## 3. Unsere Umsetzung

- **Code:** `vafqmc_par.py` (Treiber), `vafqmc_mf.py` (kanonischer Ansatz), `vafqmc_nambu.py` (Nambu/BCS), `vafqmc_fast.py`
  (fusionierter Gradient), `vafqmc_rho.py` (Steifigkeit). Laufzeitumgebung: JAX, conda env `NetKet`.
- **Parameter:** `alpha` (Einteilchenteil des Propagators: $t$, $t'$, $t''$, $D_{AF}$, im Nambu-Fall zusätzlich $\mu$, $\Delta$),
  `alpha0` (Mean-Field-Hamiltonoperator des Startzustands: $t'_0$, $t''_0$, $D_{AF0}$, im Nambu-Fall $\mu_0$, $\Delta_0$), `w`
  (Aufteilung der Zeitschritte), `c` (Feldkopplung); mit Streifen zusätzlich Spaltenprofile `sm`, `sv`, `sm0`, `sv0`.
- **Sampling:** Ising-Felder, Einzelflip-Metropolis mit Woodbury-Updates (Rang 1 kanonisch, Rang 2 Nambu), viele Ketten parallel.
- **Genauigkeit:** Propagation in float32 mit voller Matmul-Präzision, Parameter, Gradient und SR in float64. Geprüft: f32 gegen f64
  auf denselben Konfigurationen, Abweichung 2·10⁻⁷ pro Platz.
- **Speicher:** Auswertungen laufen in Blöcken (`--chunk`); bei großen Clustern und Projektion `--chunk 4–16`.

---

## 4. Die drei Ansätze

| Ansatz | Start-/Mean-Field-Zustand | wann | Vorzeichen |
|---|---|---|---|
| **kanonisch** (`--mf`) | Slater-Determinante, feste Teilchenzahl | Normalzustand, Referenz, große Cluster | gut |
| **Nambu/BCS** (`--nambu --nproj`) | BCS-Zustand mit d-Wellen-Paarung, Projektion auf $N_0$ | Paarung testen | schlecht bei $U=8$ |
| **Streifen** (`--stripe P`, kanonisch oder Nambu) | Spaltenprofile für Spin- und Ladungsdichte, Periode $P$ | Konkurrenz Streifen/Paarung | gut (ohne Paarung) bis mäßig |

**Teilchenzahlprojektion.** Ein BCS-Zustand hat keine feste Teilchenzahl. Wir projizieren mit
$P_{N_0} = \frac1{N_q}\sum_q e^{i\varphi_q(N-N_0)}$, $\varphi_q=\pi q/N_q$. Das halbe Gitter projiziert auf $N\equiv N_0 \bmod 2N_q$;
die Verteilung von $U(x)|\mathrm{BCS}\rangle$ muss also schmaler als $\pm N_q$ sein. Bei $U=8$ heißt das $N_q=16$ (Abschnitt 8).

**Zentrierung.** Das chemische Potential im Propagator verschiebt bei fehlender Propagator-Paarung nur die Teilchenzahlverteilung
(exakte Eichung für den projizierten Zustand), bestimmt aber, wie oft das Sampling den Sektor $N_0$ trifft. `--mu_center 0.1`
führt es nach jeder Iteration nach, so dass die Verteilung bei $N_0$ zentriert bleibt; im Burn-in wird außerdem das Gewicht am
Aliasing-Rand gemeldet (Warnung bei > 10⁻²).

---

## 5. Der Arbeitsablauf an einem Beispiel

### Zum Ausprobieren: 4×4 auf der CPU

$U=8$, $t'=0$, 5+5 Elektronen: dasselbe System wie im NQS-Tutorial (dort Abschnitt 4), exakt lösbar und in rund einer Minute gerechnet. Im
Verzeichnis `code/`:

```bash
export JAX_PLATFORMS=cpu
S="4 4 5 5 8.0 --mf 4 --tau 0.5 --chains 256 --nsub 4"
python vafqmc_par.py $S --lr 0.1 --sr_eps 0.01 --kl 0.01 --maxstep 0.05 \
       --iters 150 --navg 50 --every 25 --neval 0 --seed 1 k44
python vafqmc_par.py $S --init k44.pkl --iters 0 --neval 2000 --seed 2 k44_ev
```

Die Zahlen am Anfang sind $L_x$, $L_y$, $N_\uparrow$, $N_\downarrow$, $U$; das letzte Wort ist der Name des Laufs. Die erste Zeile trainiert (19 s auf
dem i9), die zweite wertet den fertigen Zustand mit frischen Stichproben aus (42 s). Es zählt nur die Zeile `final:` der Auswertung:

| | Energie | Parameter |
|---|---|---|
| VAFQMC, Auswertung mit `--seed 2` | −17.504(7) | 12 |
| VAFQMC, Auswertung mit `--seed 3` | −17.510(6) | 12 |
| NQS, kleines Netz | −17.4936(14) | 4500 |
| exakt (ED) | −17.5104 | – |

Das mittlere Vorzeichen ist 0.997: Ein ungepaarter Zustand mit geschlossener Schale macht hier kein Vorzeichenproblem. Der Fehlerbalken ist größer als beim NQS,
weil die Auswertung kurz ist.

### Der große Fall: 12×12 mit Paarung

Beispiel: Xu-Punkt, 12×12, $U=8$, $t'=-0.2$, 63+63 Elektronen (Dotierung 1/8). Die vollständigen Skripte liegen in
`code/runs/v3060t/` und `code/runs/v3090x/` (`job*.sh`, `next*.sh`). Alle Befehle startet man in dem Verzeichnis mit den Programmen.

**Auf der GPU rechnen:** Ohne Angabe läuft das Programm auf der CPU. Für die GPU braucht es `export JAX_PLATFORMS=cuda` und in jedem Aufruf `--ndev 1` (unten schon enthalten). Auf der CPU wären die projizierten 12×12-Rechnungen
viele Stunden lang.

**Ohne Training einsteigen:** Die trainierten Zustände (rund 15 Zahlen pro Datei) liegen in `code/ref/params/`, die Twists in `code/ref/xu_twists.txt`. Damit kann man direkt mit Schritt 4 beginnen;
fertige Befehle, auch für die Streifen und die Positivkontrolle, stehen in [code/ref/README.md](../code/ref/README.md).

**Schritt 0: Schalen prüfen.** Freies Spektrum für die Randbedingungen ansehen (Schalen-Tutorial, Abschnitt 2). 12×12 PBC mit 63
pro Spin ist geschlossen (Lücke 0.20), gut für den kanonischen Start.

**Schritt 1: kanonisch trainieren** (große Schritte, schnell, fast vorzeichenfrei):

```
export JAX_PLATFORMS=cuda
H="12 12 63 63 8.0 --ndev 1 --tp -0.2 --af 0.05 --af0 0.0 --f32 --chains 512 --chunk 64 --nsub 4 --sr_eps 0.01 --kl 0.01
   --maxstep 1 --mf 4 --tau 0.5 --burn 200 --every 10 --phi_gap 0.03"
python vafqmc_par.py $H --lr 0.3 --decay 150 --kl_decay --iters 300 --navg 50 --neval 0 xc
python vafqmc_par.py $H --init xc.pkl --iters 0 --neval 120 --pair xc_ev        # Auswertung: E/N = -0.7345(8)
```

**Schritt 2: in den Nambu-Ansatz umrechnen**, am Trainings-Twist, mit kleinem Startwert der Paarung (BCS) bzw. ohne (normal):

```
TWIST=0.222,0.062 python can2nambu.py xc.pkl xc2n_b.pkl 12 12 126 0.02     # BCS-Start, mu0 so dass <N> = 126
TWIST=0.222,0.062 python can2nambu.py xc.pkl xc2n_n.pkl 12 12 126 0.0      # Normalzustand, mu0 in der Lücke
```

Die Umrechnung reproduziert den kanonischen Zustand exakt (lokale Energie gleich bis 10⁻¹¹ pro Konfiguration), solange die Orbitale
aufbau-artig sind (Abschnitt 8).

**Schritt 3: projiziertes BCS trainieren** (kleine Schritte; die Paarung ist frei):

```
C="12 12 63 63 8.0 --ndev 1 --tp -0.2 --nambu --mf 4 --tau 0.5 --nproj 16 --n0 126 --f32 --chains 512 --nsub 4 --burn 200 --every 10"
python vafqmc_par.py $C --init xc2n_b.pkl --tsx 0.222 --tsy 0.062 --mu_center 0.1 --chunk 16 --sr_eps 0.01 --kl 0.01 \
       --maxstep 0.05 --phi_gap 0.0 --lr 0.1 --decay 150 --navg 30 --iters 150 --neval 0 xb
```

**Schritt 4: an mehreren Twists auswerten**, gepaart und ungepaart:

```
python vafqmc_par.py $C --init xb.pkl  --tsx $sx --tsy $sy --mu_center 0.1 --iters 0 --neval 160 --pair --burn 100 xb_$sx_$sy
python vafqmc_par.py $C --init xc2n_n.pkl --set alpha0:3=$mu --tsx $sx --tsy $sy --iters 0 --neval 120 --pair --burn 100 xn_$sx_$sy
```

($\mu_0$ des Normalzustands für jeden Twist aus `mu_twists.py`; die Twists aus dem irreduziblen Bereich, Abschnitt 6.)

**Schritt 5: Steifigkeiten** an denselben Twists: `--rho_a` (lokal, x und y), `--rho_a --rho_q 1 --rho_q_only` (transversal).

**Für einen fairen Energievergleich** müssen beide Zustände gleich lange trainiert sein. In diesem Ablauf ist nur der gepaarte nachtrainiert; seine tiefere Energie beweist deshalb noch keinen Gewinn durch Paarung. Für
Paarplateau und Steifigkeiten spielt das keine große Rolle.

**Genauigkeit:** Mit `--f32` oder `--nambu` stabilisiert das Programm die Rechnung von selbst (`VAFQMC_QR=2`). Schaltet man das ab, werden gepaarte Zustände in einfacher Genauigkeit unbemerkt falsch, im Test um 1 % in der Energie.

---

## 6. Twists

- **Uniforme Eichung.** `--tsx/--tsy` setzen $\theta=2\pi s$ mit $s\in[-\tfrac12,\tfrac12)$; jede Bindung trägt die Phase $\theta/L$.
  Die Orbitale bleiben periodische ebene Wellen, der Twist steckt in den Besetzungen.
- **Paar-Windung.** Der Paarungsterm bekommt $e^{i\pi n(x_i+x_j)/L}$ mit $n=\mathrm{round}(2s)$: Die Paare tragen den kleinsten
  möglichen Suprastrom. `--wind nx,ny` erzwingt eine Windung (für $E(\theta)$-Zweige).
- **Irreduzibler Bereich.** $s$ und $-s$ sind gleichwertig ($\varepsilon_k=\varepsilon_{-k}$); $s=0$ oder $\tfrac12$ erhält
  Spiegelentartungen. Auf quadratischen Clustern reicht $0<s_y<s_x<\tfrac12$, auf Rechtecken $0<s_x,s_y<\tfrac12$.
- **Twist-Mittelung.** Mittelt man über ~10 Twists, verschwinden die Schalen; das freie Gas liegt dann auf 10⁻⁴ am Limes. Das ist
  das Gegenmittel zum Schaleneffekt (Schalen-Tutorial, Abschnitt 6).
- **Trainieren bei einem Twist, auswerten bei allen.** Die ~15 Parameter beschreiben glatte Eigenschaften; die Besetzung passt sich
  über den Mean-Field-Zustand an jedem Twist selbst an.

---

## 7. Messgrößen und was sie aussagen

| Größe | Option | was sie misst | Vorsicht |
|---|---|---|---|
| Energie | (immer) | Konkurrenz der Phasen | gleiche Randbedingungen/Twists vergleichen |
| $P_d(r)$ | `--pair` | d-Wellen-Paarkorrelation | auf kleinen Clustern vom unverbundenen Anteil dominiert |
| $P_d^\mathrm{vert}=P_d-P_d[GG]$ | `--pair` (Nambu) | Paarkorrelation ohne Normalanteil; Plateau $=4\Delta_d^2$ | Twist-Mittel nehmen |
| lokale Steifigkeit $\rho$ | `--rho_a` | Krümmung $d\langle J\rangle/dA$ am festen Zustand: Drude-artig, obere Schranke für $D_s$ | trennt Metall und Supraleiter nicht |
| transversale Antwort $\rho_T(q)$ | `--rho_a --rho_q 1` | Meißner-Antwort; $\rho_T(q\to0)=D_s$ | bei $q=2\pi/L$ gedämpft, wenn $q\xi>1$ |
| $E(\theta)$-Zweige | `--tsx --wind` | Periode $h/2e$, Krümmung = $D_s$ | trägt bei d-Wellen-Paarung auf kleinen Clustern nicht (Knoten) |

**Positivkontrolle.** Das attraktive 8×8-Modell ($U=-4$, s-Welle) zeigt alles, was ein Supraleiter zeigen muss: zwei
Parabelzweige mit Kreuzung bei $\theta=\pi/2$ (Periode $h/2e$), Krümmung $\rho_s=0.15$–$0.16$, je nach angepasstem Bereich, verträglich mit
$\rho_a=0.164$ aus dem Gradienten und 0.157(4) aus DQMC.

![Positivkontrolle E(theta)](fig/vafqmc_positivkontrolle.png)

*Feste Parameter, keine Nachoptimierung pro Twist; Fehlerbalken kleiner als die Punkte.*

Bei d-Wellen-Paarung schließt der Doppler-Effekt die Quasiteilchenlücke schon vor $\pi/2$ (12×12, $U=8$: bei $\theta/2\pi\approx0.16$).
Dort bleibt für die Frage „superfluid oder Drude“ die transversale Antwort; am Xu-Punkt trennt sie gepaart und ungepaart klar (Abschnitt 9).

---

## 8. Fallstricke

Alle diese Fehler sind uns tatsächlich passiert.

| Symptom | Ursache | Abhilfe |
|---|---|---|
| fast nur verworfene Schritte („rejected by phi_gap“), Lücke 0.0000 | Startzustand mit entarteter Fermi-Kante, z. B. AF-Startfeld `--af0 0.3` mit $t'$, oder Streifen in x mit ungeradem $N$ pro Spin ($\pm k_y$ entartet) | `--af0 0.0`; kleiner Twist in der Streifenrichtung |
| projizierte Energie viel zu hoch (12×12: $E/N=-0.49$ statt $-0.73$) | Aliasing: $N_q$ zu klein, die Zentrierung rastet auf $N_0\pm2N_q$ ein | $N_q=16$ bei $U=8$; Warnung im Burn-in beachten |
| $\langle s\rangle\to0$ im projizierten Training | Propagator-$\mu$ driftet frei (Eichrichtung) | `--mu_center 0.1` |
| $\langle s\rangle\approx0.01$ in Auswertungen an anderen Twists | Zentrierung nur am Trainings-Twist | `--mu_center` auch in der Auswertung (wirkt im Burn-in) |
| gepaarter Zustand mit $\langle s\rangle\approx0.03$–0.08 | echtes Vorzeichenproblem der Paarung bei $U=8$ (nicht das Umgewichten: projiziertes Sampling `--psample` hilft kaum) | mehr Messungen; gepaarte Größen sparsam einsetzen |
| umgerechneter Streifenzustand hat andere Energie | kanonischer Zustand am Twist mit adiabatisch verfolgten Orbitalen, Nambu nimmt aufbau-artige | beide Varianten im Nambu-Pfad trainieren |
| Auswertung bricht sofort ab | `--corr` gibt es im Nambu-Pfad nicht | weglassen |
| „SC-Signal“ auf offener Schale | Schaleneffekt | Schalen-Tutorial |

**Hardware** (12×12, projiziert, $N_q=16$, gemessen): 3060 ≈ 49 s/Iteration, 3090 ≈ 31 s (Faktor 1.6), TITAN Xp ≈ 3060.
Zwei Läufe auf einer Karte bringen zusammen nur 5 % mehr Durchsatz: hintereinander rechnen. Auf vast.ai: Warteschlange `next.sh`,
Watcher `code/vast/watch_v.sh`, Selbstzerstörung nach 20 min Leerlauf ([betrieb.md](betrieb.md)).

---

## 9. Lehrbeispiel: der Xu-Punkt

$U=8$, $t'=-0.2$, Dotierung 1/8. Xu et al. (Science 2024) finden dort mit Paarfeld, Twist-Mittelung und doppelter Extrapolation
$\Delta_d = 0.017(3)$, entsprechend einem Plateau $4\Delta_d^2\approx0.0012$, und Supraleitung zusammen mit teilgefüllten Streifen.

| Zustand | 12×12 $E/N$ | $P_d^\mathrm{vert}$-Plateau | 16×8 $E/N$ | $P_d^\mathrm{vert}$-Plateau |
|---|---|---|---|---|
| homogen normal (Twist-Mittel) | −0.7359 | 0.00005 | −0.7343 | 0.00013 |
| homogen BCS (Twist-Mittel) | −0.7425 | 0.0031 | −0.7368 | 0.0012 |
| Streifen ohne Paarung | −0.7405 (Twist (0,0.13)) | ~0.0006 | **−0.7469** (APBC-y) | ~0.0001 |
| Streifen plus Paarung | −0.7416 (Twist (0,0.13)) | **~0.0013** | −0.7467 | ~0.0002 |

Lokale Steifigkeit am jeweils selben Basispunkt (x quer, y entlang der Streifen):

| Zustand | 12×12 $\rho_x$ / $\rho_y$ | 16×8 $\rho_x$ / $\rho_y$ |
|---|---|---|
| homogen normal (Basispunkt wie Streifen) | 0.072 / 0.072 | 0.070 / 0.069 |
| homogen normal (Twist-Mittel, 4 Twists) | 0.067 / 0.067 | 0.069 / 0.072 |
| homogen BCS (Twist-Mittel, 10 Twists) | 0.061 / 0.060 | 0.065 / 0.063 |
| Streifen ohne Paarung | 0.013 / 0.021 | −0.003 / 0.026 (halbgefüllt) |
| Streifen plus Paarung | 0.018 / 0.024 | 0.001 / 0.030 |

Transversale Antwort $\rho_T$ bei $q=2\pi/12$ (12×12, Mittel über 10 Twists; der superfluide Anteil):

| Zustand | $\rho_{T,x}$ | $\rho_{T,y}$ |
|---|---|---|
| homogen BCS | **+0.0153(20)** | **+0.0139(23)** |
| homogen normal | −0.0033(9) | −0.0031(7) |
| freies Gas | −0.006 | −0.003 |

Was man daraus lernt:

1. Auf 16×8 gewinnt ein halbgefüllter Streifen ohne Paarung klar; auf 12×12 liegen homogene Paarung und Streifen plus Paarung
   innerhalb ~0.001 pro Platz gleichauf. Das Plateau von Streifen plus Paarung auf 12×12 entspricht $\Delta_d\approx0.018$, nahe an
   Xus Wert, aus einem einzigen Twist.
2. Die lokale Steifigkeit hängt kaum an der Paarung (gepaart ≈ ungepaart), aber stark an den Streifen: Sie fällt von ~0.07 auf
   0.01–0.025. Paarung auf dem Streifen hebt sie wieder etwas an (Josephson-Kopplung zwischen den Streifen).
3. Die transversale Antwort trennt, was die lokale Steifigkeit nicht trennt: Der ungepaarte Zustand reagiert wie das freie Gas
   (Metall): schwach und mit negativem Vorzeichen, das ist gewöhnlicher Bahnmagnetismus und verschwindet bei langen Wellen. Der gepaarte hat an allen 10 Twists eine positive Meißner-Antwort, +0.0146(18). Das ist superfluides Gewicht, das an
   der Paarung hängt, etwa 25 % der lokalen Steifigkeit; ein Teil des Abstands ist die Dämpfung bei $q=2\pi/12$.
4. Für die Kette heißt das: Ob die Steifigkeit 0.07 oder 0.02 ist, entscheidet die Streifenkonkurrenz, nicht die Paarungsstärke.
   Das Experiment (Hg1201 unterdotiert: $J\approx0.036\,t$; optimal $0.046\,t$) liegt dazwischen.

---

## 10. Was in die $T_c$-Kette eingeht, und was offen ist

- **Eingang:** $\rho$ aus der lokalen Krümmung ist eine obere Schranke für $\rho_s$ ($D_s\le D$). Mit Streifen liegt sie in der
  Größenordnung, die das Experiment verlangt.
- **Transversal auf den Streifen (22.12., je ein Twist):** Paarung ändert $\rho_T$ um höchstens ~0.003, also kein klarer Meißner-Anteil.
  Entlang der Streifen ist $\rho_T$ schon ohne Paarung positiv; dort zählt nur der Vergleich mit dem ungepaarten Zustand.
- **Offen:** Streifen plus Paarung bei weiteren Twists; ein zweites $q$ bzw. eine größere Zelle gegen die $q$-Dämpfung; Hg-Parameter ($t''=0.18$, $p\approx0.16$), wo Streifen
  schwächer sein sollten; Größenabhängigkeit (16×16 mit kanonischem Normalzustand und Streifen, sign-günstig).

---

## Anhang: Dateien

| Datei | Zweck |
|---|---|
| `vafqmc_par.py` | Treiber: Training, Auswertung, alle Optionen |
| `vafqmc_mf.py` | kanonischer Ansatz (Sorella), Streifenprofile |
| `vafqmc_nambu.py` | Nambu/BCS-Ansatz, Twist, Paar-Windung, Projektion, projiziertes Sampling, Schätzer ($P_d$, $G(r)$, Steifigkeit) |
| `vafqmc_fast.py` | fusionierter Gradient |
| `vafqmc_rho.py` | Hopping-Ableitungen für die Steifigkeit (auch am Twist) |
| `can2nambu.py`, `mu_twists.py` | Umrechnung kanonisch → Nambu; $\mu_0$ pro Twist |
| `diag_sectors.py`, `time_sweep.py` | Teilchenzahlverteilung (Aliasing); Sweep-Zeiten |
| `test_*.py` | exakte Tests: `test_twist_exact.py`, `test_twist_free.py`, `test_rho_twist.py`, `test_rhoT_twist.py`, `test_psample.py`, `test_stripe_nambu.py` |
| `tut_klein.py` | kleine exakte Beispiele: ein Platz, acht Plätze (Abschnitt 2), zwei Plätze (NQS-Tutorial) |
| `fig_vafqmc.py`, `fig_pd_limes.py`, `fig_schalen.py` | Abbildungen der Tutorials |
| `ref/` | gezeichnete Zahlen und trainierte Zustände |

Rohdaten (nicht im Repository): `data/nqs/v3060t/run` (12×12), `data/nqs/v3090x/run` (16×8, Streifen), `data/nqs/vtrans` (transversal), `data/nqs/box_ps`
(Roth, geschlossene Schale), `data/attr88` (Positivkontrolle). Protokoll: [projekt_hg1201.md](projekt_hg1201.md), Abschnitt 20./21.12.

## Quellen

Vollständige Angaben mit DOI: [literatur.md](literatur.md).

- S. Sorella, arXiv:2101.07045 (variationelles Hilfsfeld-QMC; Grundlage unseres Ansatzes, Gl. 21 für den BCS-Fall).
- Struktur des Codes (Reweighting-Gradient) nach hafqmc: Chen, Zhang, E, Car, github.com/y1xiaoc/hafqmc (Apache-2.0).
- H. Xu et al., Science 384, eadh7691 (2024), arXiv:2303.08376.
- Roth et al., arXiv:2511.07566 (Schaleneffekt, siehe Schalen-Tutorial).
