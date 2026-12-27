# Ein Faktor auf dem Feld: bessere Steifigkeiten ohne neues Training

Wer Steifigkeiten mit VAFQMC misst, findet hier eine Verbesserung der Methode aus [tutorial_steifigkeit.md](tutorial_steifigkeit.md); dessen Abschnitte 5 und 11 werden vorausgesetzt. VAFQMC selbst: [tutorial_vafqmc.md](tutorial_vafqmc.md). Stand 26.12.2026.
Abschnitte 1–9 anschaulich, 10 mit Beweisen, 11 zum Restfehler und zu zwei Faktoren, 12 mit weiteren Proben, 13 zur Paarung, 14 zum Vergleich mit der Optik, 15 zur Literatur.

**Kurz.** Unsere VAFQMC-Zustände geben zu wenig nach, wenn man ein Feld anlegt. Deshalb kommt die Steifigkeit $\rho$ zu groß heraus. Ein einziger zusätzlicher Parameter behebt einen großen Teil davon: Der Zustand darf auf das $g$-fache Feld reagieren statt auf das einfache. Den besten Wert von $g$ kann man aus einer
Stichprobe *ohne* Feld ausrechnen. Auf 4×4 sinkt $\rho$ damit von 0.091 auf 0.075 (Xu, exakt 0.059) und von 0.206 auf 0.200 (Hg, exakt 0.200). Im Mittel über mehrere Randbedingungen bleibt bei kurzer Projektion aber ein Fehler von 17 bis 28 % (Abschnitt 12). **Der Faktor macht den Fehler kleiner, er beseitigt ihn nicht.**

---

## 1. Das Problem

Die Steifigkeit sagt, wie stark die Energie wächst, wenn man ein kleines gleichförmiges Vektorpotential $A$ anlegt:

$$E(A)=E_0+2N\rho A^2 .$$

Dabei passieren zwei Dinge. Die Energie steigt, weil das Feld am Zustand zieht. Und sie sinkt wieder etwas, weil der Zustand nachgibt. Gibt der Zustand in unserer Rechnung zu wenig nach, bleibt $E(A)$ zu groß und damit auch $\rho$.

Bisher haben wir dem Zustand vorgeschrieben, *wie* er nachgibt: Jeder Hüpfterm im Projektor und im Startzustand bekommt dieselbe Feldphase wie im Hamiltonoperator. Das klingt zwingend, ist es aber nicht. Der Hamiltonoperator ist vorgegeben. Unser Zustand dagegen ist ein Ansatz, und in einem Ansatz darf man alles so
wählen, dass die Energie möglichst klein wird.

**Die Idee:** Der Hamiltonoperator sieht das Feld $A$, der Zustand das Feld $g\,A$. Der Faktor $g$ ist frei.

- $g=0$: Der Zustand bleibt starr.
- $g=1$: wie bisher.
- $g>1$: Der Zustand reagiert stärker, als das Feld es vorgibt.

## 2. Ein Bild mit Federn

Man denke an ein Gewicht an mehreren Federn, die nebeneinander hängen: harte und weiche. Das Feld zieht mit einer Kraft, und die Federn dehnen sich. Je weicher eine Feder, desto weiter.

Unser Ansatz projiziert nur für eine kurze Zeit $\tau$. In dieser Zeit schwingen die harten Federn ein, die weichen bleiben fast stehen ([Steifigkeits-Tutorial](tutorial_steifigkeit.md), Abschnitt 11). Es fehlt also Dehnung. Mit $g>1$ ziehen wir an allen Federn etwas stärker. Die harten dehnen sich dann etwas zu weit, die weichen kommen dafür ihrer
richtigen Länge näher. Es ist ein Kompromiss, aber der beste, den ein einziger Parameter erlaubt.

Daraus folgt auch: Mit längerem $\tau$ muss $g$ gegen 1 gehen. Ein vollständig projizierter Zustand reagiert von selbst richtig.

## 3. Die Rechnung

Ohne Feld ist unser Zustand reell. Dann kann die Energie nicht vom Vorzeichen des Feldes abhängen, und für kleine Felder ist sie quadratisch:

$$E(A,g)=E_0+\tfrac12A^2\,\big[\,K+2g\,b+g^2H\,\big].$$

| Größe | Bedeutung | Xu, 4×4, $\tau=0.5$, geteilt durch $4N$ |
|---|---|---|
| $K=\langle\partial^2H/\partial A^2\rangle$ | was das Feld kostet, wenn nichts nachgibt | 0.143 |
| $b=\partial\langle J\rangle/\partial(gA)$ | wie stark das Feld am Zustand zieht (negativ) | −0.052 |
| $H=\partial^2E/\partial(gA)^2$ | was es kostet, den Zustand zu verbiegen (positiv) | 0.040 |

Der beste Faktor ist das Minimum einer Parabel:

$$g^*=-\frac{b}{H},\qquad \rho^*=\frac{1}{4N}\Big[K-\frac{b^2}{H}\Big].$$

Eingesetzt: $g^*=0.052/0.040\approx1.31$ und $\rho^*=0.143-0.052^2/0.040\approx0.075$.

![Steifigkeit gegen den Faktor](fig/feldfaktor.png)

*4×4, 7+7 Elektronen, $U=8$, $\tau=0.5$. Blau: Krümmung der Energie, mit statistischem Fehler. Orange: dieselbe Steifigkeit, aus dem Strom bestimmt. Quadrat: unser bisheriger Wert. Offener Kreis: Energiekrümmung desselben Zustands. Gefüllter Kreis: bester Faktor. Schwarz: exakt.*

## 4. Warum der alte Wert doppelt daneben lag

Im Bild gibt es bei $g=1$ zwei verschiedene Werte: 0.091 aus dem Strom und 0.079 aus der Energie. Es ist aber derselbe Zustand. Wie kann das sein?

Wir haben immer $\rho=\frac{1}{4N}\,d\langle J\rangle/dA$ gemessen. Dahinter steckt der Satz von Hellmann und Feynman: Die Ableitung der Energie nach dem Feld ist der Strom. Vollständig heißt die Ableitung aber

$$\frac{dE}{dA}=\langle J\rangle+(\text{Änderung der Energie, weil sich der Zustand mit dem Feld ändert}).$$

Der zweite Teil fällt nur weg, wenn der Zustand in genau dieser Richtung optimal ist. Bei $g=1$ ist er das nicht. In Formeln:

- aus dem Strom: $\rho_J(g)=\frac{1}{4N}[K+g\,b]$, eine Gerade
- aus der Energie: $\rho_E(g)=\frac{1}{4N}[K+2g\,b+g^2H]$, eine Parabel

Beide schneiden sich bei $g=0$ und genau im Minimum $g^*$. Das ist eine nützliche Probe: **Stimmen Strom und Energiekrümmung überein, reagiert der Zustand so gut, wie dieser eine Parameter es zulässt.** Liegt der Strom höher, ist $g^*>1$ und der alte Wert zu groß.

Der Fehler von 0.091 gegen 0.059 zerfällt also in drei Teile (Xu, $\tau=0.5$):

| Schritt | $\rho$ | Ursache |
|---|---|---|
| Strom bei $g=1$ | 0.091 | bisheriger Wert |
| Energie bei $g=1$ | 0.079 | Messung über den Strom, obwohl der Zustand nicht optimal reagiert |
| Energie bei $g^*$ | 0.075 | Der Zustand reagierte zu schwach |
| exakt | 0.059 | Der Ansatz kann noch nicht richtig nachgeben |

## 5. Wie man misst

Man braucht keine Läufe mit Feld und kein Training. Aus den normalen Konfigurationen ohne Feld berechnet man für jede Stichprobe

- $\ell$: den Logarithmus ihres Gewichts, dazu die erste und zweite Ableitung $\ell',\ell''$ nach dem Feld im Zustand,
- $e$: die lokale Energie, mit $e',e''$,
- $J$: den lokalen Strom, mit $J'$.

Mit dem Vorzeichen $s$ und der mittleren Energie $E$ gilt

$$b=\frac{\langle s\,(\ell'J+J')\rangle}{\langle s\rangle},\qquad
H=\frac{\langle s\,[(\ell''+\ell'^2)(e-E)+2\,\ell'e'+e'']\rangle}{\langle s\rangle}.$$

Die Klammer in $H$ kommt vom Umgewichten: Ändert sich der Zustand, ändert sich das Gewicht jeder Stichprobe. Alle Ableitungen liefert die automatische Differentiation, auf Rundungsfehler genau.

**Im Programm:** `vafqmc_par.py … --iters 0 --rho_a --rho_fac` (gegen Ausreißer mit `--allflip`, Abschnitt 10.5). Ausgabe zum Beispiel:

```
response factor x: rigid 0.1428(0.0003)  rho_a 0.0908(0.0005)  energy curvature 0.0782(0.0014)
                   best factor 1.32(0.03): rho = 0.0741 +- 0.0022
```

**Der Preis:** eine Ableitung mehr und mehr Rauschen. Auf 4×4 ist der Fehler von $\rho^*$ etwa doppelt bis viermal so groß wie der des alten Werts.

## 6. Was wir geprüft haben

- **Die Formeln, exakt:** Auf 3×3 mit einem Zeitschritt gibt es nur 262 144 Konfigurationen. Man kann sie alle aufsummieren, statt zu würfeln. $K$, $b$ und $H$ sagen die Energie bei kleinem Feld auf $10^{-8}$ richtig voraus (`code/test_field_response.py`).
- **Das Ergebnis, gegen exakte Diagonalisierung auf 4×4** (periodischer Rand):

| | $\tau$ | bisher | Energie bei $g=1$ | bester Faktor | $g^*$ | exakt |
|---|---|---|---|---|---|---|
| Xu | 0.25 | 0.0951(4) | 0.0811(8) | **0.0753(13)** | 1.41 | 0.0588 |
| Xu | 0.5 | 0.0914(6) | 0.0791(9) | **0.0752(14)** | 1.31 | |
| Hg | 0.25 | 0.2110(4) | 0.2042(6) | **0.2024(7)** | 1.27 | 0.1999 |
| Hg | 0.5 | 0.2059(4) | 0.2009(5) | **0.2001(6)** | 1.16 | |
| Xu | 1.0 | 0.0708(4) | 0.0635(19) | **0.0627(24)** | 1.11 | |
| Hg | 1.0 | 0.1986(2) | 0.1999(6) | **0.1998(5)** | 0.97 | |

- **Was man daran sieht:** Der Fehler schrumpft auf die Hälfte (Xu) oder fast auf null (Hg). $g^*$ sinkt mit längerem $\tau$, wie in Abschnitt 2 erwartet, und bei $\tau=1$ ist auch Xu nahe am exakten Wert.
- **Warum 0.25 und 0.5 dasselbe geben:** Das Training verändert die Stärke von Hüpfen und Abstoßung im Projektor. Die *wirksame* Zeit (Hüpfen) ist 0.35, 0.43 und 0.93, die ersten beiden Zustände sind sich also sehr ähnlich.
- **Mehr Parameter helfen kaum:** Ein eigener Faktor für jeden Hüpfterm bringt nichts (0.075), zwei weitere Stromformen dazu höchstens 0.002 (0.073(2)). Ob es hilft, jeden Zeitschritt getrennt einzustellen oder die Hilfsfelder selbst reagieren zu lassen, ist offen. Dort war das Rauschen viel zu groß.

## 7. Ist das geschummelt?

Nein. Der exakte Wert geht nirgends ein. $g$ wird allein dadurch bestimmt, dass die Energie möglichst klein wird, wie jeder andere Parameter des Ansatzes. Für jedes $g$ ist der Zustand eine erlaubte Wellenfunktion.

Eine Schranke für $\rho$ bekommt man trotzdem nicht. Die Energie liegt mit und ohne Feld über der exakten, aber der *Unterschied* der beiden kann in beide Richtungen falsch sein. Sicher ist nur: Innerhalb unseres Ansatzes ist $\rho^*$ die beste Wahl.

## 8. Grenzen

- **Mit Twist wird die Formel länger.** Die einfache Form braucht einen Rand, an dem ohne Feld kein Strom fließt (periodisch oder antiperiodisch). An einem allgemeinen Twist ist
  $$b=\frac{\langle s\,(\ell'J+J')\rangle}{\langle s\rangle}-\langle J\rangle\langle\ell'\rangle,$$
  und zu $H$ kommt $-2\langle\ell'\rangle\,E'$ hinzu, mit $E'$, der ersten Ableitung der Energie nach dem Feld im Zustand. $K-b^2/H$ ist dann die Krümmung, nachdem man den Twist des Zustands optimal nachgestellt hat. Das ist eingebaut und exakt geprüft (`code/test_rho_factor_n.py`).
- **Gepaarte Zustände** gehen auch, ohne Teilchenzahlprojektion. Man muss dann $E-\mu N$ statt $E$ nehmen (eingebaut, exakt geprüft mit `code/test_rho_factor_n.py`).
- **Die Teilchenzahl** muss bei gepaarten Zuständen genau eingestellt sein. Ein Elektron mehr senkt $\rho$ auf 12×12 um etwa 0.003.
- **Das Vorzeichen.** Ist $\langle s\rangle$ klein, wird $H$ zu verrauscht. Auf 12×12 rechnen wir deshalb mit kürzerer Projektion.
- **Die transversale Antwort** haben wir so noch nicht gemessen. Auch dort wäre ein Faktor erlaubt. Dann muss die Kontrolle ohne Paarung weiterhin null ergeben. Das wäre ein guter Test.

## 9. Was es für die Kette bedeutet

Noch nichts Endgültiges.

| 12×12, Dotierung 1/8 | bisher | bester Faktor |
|---|---|---|
| **Xu-Punkt, gepaart** (Mittel aus drei Projektionszeiten) | 0.065–0.071 | **0.058(1)** |
| Xu-Punkt, ungepaart, $\tau=0.27$ | 0.0895(1) | 0.071(1) |
| Hg, ungepaart, $\tau=0.27$ | 0.1035(1) | 0.095(2) |

In den Zahlen für $T_c$ ([weg_hg1201_tc.md](weg_hg1201_tc.md)) steckt 0.061 für den gepaarten Zustand, mit der alten Methode bei längerer Projektion gemessen. Der neue Wert ist rund 5 % kleiner, und $T_c$ sinkt im gleichen Verhältnis, homogen am Xu-Punkt also von etwa 120 K auf etwa 115 K. Zwei Faktoren ändern daran
nichts (Abschnitt 11.5). Hg ist ungepaart rund ein Drittel steifer als der Xu-Punkt. Das ändert die Aussagen der Kette nicht: Auch mit Faktor ist das homogene Modell steifer als das Material (gemessen 0.042 bei optimaler Dotierung).

Zum Vergleich mit anderen Methoden haben wir zwei weitere Sätze von Hüpftermen gerechnet (12×12, gepaart, $\tau=0.35$, ein Faktor, Mittel aus drei Rändern). Die Werte der Cluster-DMFT stehen in [tutorial_cluster_dmft.md](tutorial_cluster_dmft.md), Abschnitt 8.

| Hüpfterme, Dotierung 1/8 | bisher | bester Faktor | Cellular DMFT / DCA (16 Badzustände) |
|---|---|---|---|
| $t'=t''=0$ | 0.076 | 0.071(1) | 0.040 / 0.064 |
| $t'=-0.3$, $t''=0.2$ | 0.117 | 0.102(2) | 0.065 / 0.082 |

VAFQMC liegt mit Faktor 10 bis 25 % über der DCA und weit über der Cellular DMFT. Nach Abschnitt 12.4 ist ein Teil davon zu kurze Projektion. Die drei Ränder streuen zwischen 0.069 und 0.075 und zwischen 0.090 und 0.111, mehr als der statistische Fehler.

---

## 10. Streng: Genauigkeit, Rauschen und Voraussetzungen

Dieses Kapitel leitet her, *warum* der Faktor hilft, *wie genau* das Ergebnis ist und *was* man dafür voraussetzen muss. Am Ende stehen die Vergleiche mit unseren Tests. Sätze mit Beweis sind als **Satz** gekennzeichnet, alles andere als **Annahme**, **Modell** oder **Abschätzung**.

### 10.1 Voraussetzungen

$\hat H(A)=\hat H_0+A\,\hat J+\tfrac12A^2\hat D+\dots$ ist der Hamiltonoperator im Feld, $\mathcal K$ die komplexe Konjugation in der Ortsbasis. Der Ansatz ist $|\psi(a)\rangle$; $a$ ist das Feld, das der Zustand sieht.

| | Voraussetzung | bei uns erfüllt? |
|---|---|---|
| **V1** | $\mathcal K\hat H(A)\mathcal K=\hat H(-A)$ | ja, an periodischen und antiperiodischen Rändern. An allgemeinen Twists nein, dort gilt die längere Formel aus Abschnitt 8 |
| **V2** | $\mathcal K|\psi(a)\rangle=|\psi(-a)\rangle$, glatt in $a$, nicht null | ja: Alle Parameter, Hilfsfelder und Gewichte sind reell, $a$ steht nur in Peierls-Phasen. Glatt, solange $\varphi_{MF}$ am Ferminiveau eine Lücke hat (hier 0.07 bis 0.4) |
| **V3** | Die übrigen Parameter bleiben fest | ja. Sie dürften sich mit $A^2$ ändern; das trägt in dieser Ordnung nicht bei, wenn sie ohne Feld optimal sind |
| **V4** | $w(x)\neq0$ für alle Konfigurationen, die beitragen; $\langle s\rangle\neq0$ | ja, außer bei zufälliger exakter Null |
| **V5** | Bei schwankender Teilchenzahl: $\hat H\to\hat H-\mu\hat N$ mit $\mu=dE/dN$ | ja, $\mu\approx1.7\,t$ |

Aus V2 folgt: $\psi(0)=\psi$ ist reell, und die erste Ableitung ist rein imaginär, $\partial_a\psi=i\chi$ mit reellem $\chi$. Die Phase von $\psi(a)$ kann man so wählen, dass $\langle\psi|\chi\rangle=0$. Wir normieren $\langle\psi|\psi\rangle=1$.

### 10.2 Die Energie ist eine Parabel

**Satz 1.** Unter V1 bis V3 gilt $E(A,gA)=E_0+\tfrac12A^2[K+2gb+g^2H]+O(A^4)$ mit
$$K=\langle\hat D\rangle,\qquad b=2\,\mathrm{Re}\,\langle\psi|\hat J|\partial_a\psi\rangle,\qquad H=2\langle\chi|\hat H_0-E|\chi\rangle+2\langle\partial_a^2\psi|(\hat H_0-E)\psi\rangle .$$

*Beweis.* Konjugieren ändert einen reellen Erwartungswert nicht. Mit V1 und V2 ist also $E(A,a)=E(-A,-a)$: Alle ungeraden Ordnungen fallen weg. Die zweite Ordnung in $A$ ist $\langle\hat D\rangle$, die gemischte $\partial_a\langle\hat J\rangle$. Die zweite Ordnung in $a$ folgt durch Entwickeln von
$\langle\psi(a)|\hat H_0|\psi(a)\rangle/\langle\psi(a)|\psi(a)\rangle$. $\square$

**Satz 2 (was der Faktor leistet).** Sei $H>0$, $g^*=-b/H$ und $4N\rho^*=K-b^2/H$. Dann gilt
$$4N(\rho_a-\rho^*)=-b\,(g^*-1),\qquad 4N(\rho_E(1)-\rho^*)=H\,(g^*-1)^2 .$$
$\rho^*$ ändert sich nicht, wenn man $a$ umskaliert ($b\to cb$, $H\to c^2H$).

*Beweis.* Einsetzen. $\square$

Der alte Wert aus dem Strom liegt also um einen Betrag *erster* Ordnung in $g^*-1$ daneben, die Energiekrümmung nur *quadratisch*. Und $\rho^*$ hängt nur von der **Form** der Reaktion $\chi$ ab, nicht von ihrer Stärke.

### 10.3 Wie genau ist $\rho^*$?

**Zuerst der ideale Fall:** Ohne Feld ist der Zustand exakt, $\psi=\Psi_0$. Falsch ist nur seine Reaktion. Schreibe $\hat J=i\hat\jmath$ mit reellem $\hat\jmath$. Die exakte Reaktion ist $\chi_0=-(\hat H_0-E_0)^{-1}\hat\jmath\,\Psi_0$ (senkrecht zu $\Psi_0$). Als Skalarprodukt nehmen wir
$(u,v)=\langle u|\hat H_0-E_0|v\rangle$, die „Energie-Metrik“.

**Satz 3.** Ist $\psi=\Psi_0$ nicht entartet, dann gilt
$$\rho^*-\rho=\frac{\Lambda}{4N}\sin^2\theta\ \ge 0,\qquad \cos\theta=\frac{(\chi_0,\chi)}{\sqrt{(\chi_0,\chi_0)(\chi,\chi)}},$$
$\theta$ ist der Winkel zwischen der Reaktion des Ansatzes und der exakten. Weiter ist $4N(\rho_E(1)-\rho)=2(\chi-\chi_0,\chi-\chi_0)$ und $4N(\rho_a-\rho)=2(\chi_0,\chi_0-\chi)$.

*Beweis.* Der Term mit $\partial_a^2\psi$ fällt weg, denn $(\hat H_0-E_0)\Psi_0=0$; also $H=2(\chi,\chi)$. Weil $\hat\jmath$ antisymmetrisch ist, wird $b=2\langle\hat\jmath\,\Psi_0|\chi\rangle=-2(\chi_0,\chi)$. Für die exakte Reaktion ist $\Lambda=2(\chi_0,\chi_0)$ und $4N\rho=K-\Lambda$. Damit ist
$b^2/H=2(\chi_0,\chi)^2/(\chi,\chi)=\Lambda\cos^2\theta$. Die beiden anderen Formeln folgen durch Einsetzen. $\square$

In Federn ausgedrückt: Feder $n$ trägt den Anteil $p_n$ zu $\Lambda$ bei, und der Ansatz dehnt sie auf den Bruchteil $f_n$ der richtigen Länge. Dann ist

$$\boxed{\ \sin^2\theta=\frac{\mathrm{Var}(f)}{\langle f^2\rangle}\ },\qquad\text{Mittel mit den Gewichten }p_n .$$

**Der Fehler von $\rho^*$ ist also die Streuung der Dehnungen.** Sind alle Federn gleich weit gedehnt, egal wie weit, ist das Ergebnis exakt.

**Folgerung (Schranke).** Liegen alle $f_n$ zwischen $f_{\min}$ und $f_{\max}$, dann gilt nach der Ungleichung von Kantorowitsch
$$\rho^*-\rho\le\frac{\Lambda}{4N}\left(\frac{f_{\max}-f_{\min}}{f_{\max}+f_{\min}}\right)^2 .$$

**Satz 4 (ideale Projektion).** Für $|\psi(a)\rangle=e^{-\tau\hat H(a)}|\Psi_0\rangle$ ist $f_n=1-e^{-\tau\Delta_n}$, mit $\Delta_n=E_n-E_0$. Für lange Zeit mit der weichsten Feder $\Delta_1$ und ihrem Anteil $p_1$:
$$4N(\rho_a-\rho)\simeq\Lambda\,p_1e^{-\tau\Delta_1},\qquad 4N(\rho^*-\rho)\simeq\Lambda\,p_1(1-p_1)\,e^{-2\tau\Delta_1}.$$

*Beweis.* Störungsrechnung erster Ordnung (Duhamel) gibt für Feder $n$ das Integral $\int_0^\tau e^{-(\tau-s)\Delta_n}ds=(1-e^{-\tau\Delta_n})/\Delta_n$. Der Rest ist Satz 3 mit $f_n=1-\varepsilon_n$. $\square$

**Der Faktor verdoppelt damit die Geschwindigkeit, mit der der Fehler in $\tau$ abfällt.** Das ist der eigentliche Gewinn gegenüber der Messung über den Strom.

**Jetzt der wirkliche Fall:** Auch ohne Feld ist $\psi$ nicht exakt.

**Satz 5.** Sei $\psi(A)=\Psi_0(A)+\delta(A)$ der beste Zustand im Feld, mit $\delta\perp\Psi_0$, und $\delta_0,\delta_1,\delta_2$ seine Abweichung und deren Ableitungen bei $A=0$. Dann ist $\rho^*-\rho$ **quadratisch** in $(\delta_0,\delta_1,\delta_2)$. $\rho_a-\rho$ ist im Allgemeinen **linear**. Das Vorzeichen von $\rho^*-\rho$ ist nicht festgelegt.

*Beweis.* Der Energiefehler ist $\varepsilon(A)=\langle\delta|\hat H(A)-E_0(A)|\delta\rangle/(1+\langle\delta|\delta\rangle)\ge0$, und $4N(\rho^*-\rho)=\varepsilon''(0)$. Jeder Term der zweiten Ableitung enthält zwei Faktoren aus $\delta_0,\delta_1,\delta_2$. Bei $\rho_a$ steht dagegen
$\frac{d}{dA}\langle\psi|\hat H'(A)|\psi\rangle$; dieser Ausdruck ist nicht stationär und enthält $\delta$ einmal. $\varepsilon(A)\ge0$ legt nur $\varepsilon$ fest, nicht seine Krümmung. $\square$

*Einschränkung:* Quadratisch ist nur dann besser als linear, wenn die Fehler klein sind. Bei großen Fehlern sagt der Satz nichts.

### 10.4 Der Schätzer

**Satz 6.** Mit $w_a(x)$, dem Gewicht einer Konfiguration im Zustand mit Feld $a$, und $\ell=\ln w_a$ sind die Formeln aus Abschnitt 5 exakt, wenn man über alle $x$ summiert. Beim Würfeln mit $|w_0|$ ist jeder Zähler und Nenner erwartungstreu.

*Beweis.* $E(a)=\mathrm{Re}\sum_xn_a/\mathrm{Re}\sum_xw_a$ mit $n_a=w_ae$. Es ist $w''=w(\ell''+\ell'^2)$ und $n''=w[(\ell''+\ell'^2)e+2\ell'e'+e'']$. Die ersten Ableitungen sind nach V2 rein imaginär und fallen heraus, also $E''=(\sum n''-E\sum w'')/\sum w$. Division durch $|w_0|$ und Mitteln mit $|w_0|/Z$ ändert die Summen nicht. $\square$

### 10.5 Das Rauschen

**Fehlerfortpflanzung.** Weil $\rho^*$ ein Minimum in $g$ ist, trägt der Fehler von $g^*$ in erster Ordnung nichts bei:
$$4N\,\delta\rho^*=\delta K+2g^*\delta b+g^{*2}\delta H .$$
In zweiter Ordnung bleibt eine Verschiebung. Der Schätzwert liegt im Mittel um
$$-\frac{1}{4N}\,\frac{\mathrm{Var}(\delta b+g^*\delta H)}{H}$$
zu tief. Ein verrauschtes $\rho^*$ ist also nicht nur unsicher, sondern auch systematisch **zu klein**. Man braucht $\delta H\ll H$.

**Ausreißer.** Der Schätzer für $H$ ist $h(x)=(n''-E\,w'')/|w_0|$. Der Zähler bleibt beschränkt. Gefährlich ist nur der Nenner. *Annahme:* In der Nähe von null sind die Werte $w_0(x)$ so verteilt, dass es keinen bevorzugten Punkt gibt (glatte Dichte).

- **Reelles Gewicht** (periodischer Rand): Die Zahl der Konfigurationen mit $|w_0|<\epsilon$ wächst wie $\epsilon$. Gewürfelt werden sie mit $|w_0|$, also mit Wahrscheinlichkeit $\sim\epsilon^2$. Aus $|h|\sim1/|w_0|$ folgt
  $$P(|h|>t)\sim t^{-2}.$$
  Die Varianz divergiert dann logarithmisch: Der übliche Fehlerbalken ist nicht verlässlich.
- **Komplexes Gewicht** (`--phase`, allgemeiner Twist): Zwei Größen müssen zugleich null sein. Die Zahl wächst nur wie $\epsilon^2$, und
  $$P(|h|>t)\sim t^{-3}.$$
  Die Varianz ist endlich, der Fehlerbalken brauchbar. Große Ausreißer bleiben möglich.
- **Summe über alle Nachbarn** (`--allflip`): Man würfelt mit $\pi(x)=|w(x)|+\sum_k|w(x_k)|$, wobei $x_k$ aus $x$ entsteht, indem man das Hilfsfeld $k$ umdreht (alle Plätze, alle Zeitschritte), und gewichtet mit $w/\pi$ zurück. Null wird $\pi$ nur, wenn alle Terme null sind. Das Würfeln selbst ist einfach:
  Dreht man in einer gewöhnlichen Konfiguration ein zufällig gewähltes Feld um, hat sie genau die Verteilung $\pi$. Die Idee stammt von Wan und Zhang (2025). Ihr Zusatzterm sitzt aber nur in der Mitte der Projektion. Das reicht für Energien, nicht für unsere Ableitung nach einem Feld, das in jedem Schritt wirkt.

Verglichen auf 4×4 (Xu, $\tau=1$, Vorzeichen 0.43, gleich viele Konfigurationen):

| Sampling | Fehler von $\rho^*$ | Exponent $\alpha$ | größter Einzelwert |
|---|---|---|---|
| gewöhnlich | 0.0123 | 1.9(1) | 20 700 |
| Mittel über zwei Konfigurationen (`--flipavg`) | 0.0134 | 2.0(1) | 35 700 |
| Zusatzterm in der Mitte (Wan und Zhang, drei Stärken) | 0.008–0.011 | 1.9–2.2 | 21 900–31 900 |
| **alle Nachbarn (`--allflip`)** | **0.0075** | **2.6(1)** | 8 200 |

`--flipavg` bringt also nicht den Exponenten 3, den wir zuerst erwartet hatten: Ein einzelner zufälliger Nachbar genügt nicht. Am Vorzeichen ändert keine der Methoden etwas.

**Verlässliche Fehlerbalken im Nachhinein.** Für schwere Ausläufer geben Wan und Zhang an, wie man den Fehlerbalken korrigiert (`tail_error.py`, Bootstrap mit kleineren Teilstichproben). Für die gepaarten 12×12-Läufe mit `--phase` ändert das den 95-%-Bereich um höchstens 6 %; dort liegt $\alpha$ zwischen 3.0 und 5.2.
Ungepaart ohne Abhilfe ($\alpha=2.3$) wird er schief: nach unten 13 % weiter, nach oben 10 % enger.

Dasselbe gilt für $b$. Der zweiten Ableitung geht es also nicht grundsätzlich schlechter als der ersten; das $1/|w|^2$ und $1/|w|^3$ der einzelnen Terme hebt sich weg.

**Rundung.** Bewiesen ist die Aufhebung nur für exakte Zahlen. Der Computer addiert die einzelnen Terme, und die wachsen wie $1/|w_0|^3$. Ein Beispiel mit $w_0=0.001$, wobei alle Änderungen von $w$ und $n$ die Größe 1 haben:

| Term | was sich ändert | Wert |
|---|---|---|
| $(\ell''+\ell'^2)\,e$ | das Gewicht | $+1\,000\,000$ |
| $2\ell'e'$ | Gewicht und Energie | $+1\,998\,000\,000$ |
| $e''$ | die Energie | $-1\,998\,999\,000$ |
| **Summe** $=n''/w_0$ | | $1\,000$ |

Multipliziert mit dem Gewicht ist der Beitrag 1, also harmlos. In einfacher Genauigkeit (7 Stellen) bleibt nach der Aufhebung aber Unsinn übrig. Beim Strom sind die Terme nur $\sim1/w_0^2$, deshalb fällt es dort nicht auf. Auf 12×12 hat das einen Block zerstört: Eine einzige Stichprobe mit Gewicht
0.00009 trieb die Krümmung auf 3.9(3.8). Mit derselben Zufallsfolge und dieser Stichprobe in doppelter Genauigkeit sind es 0.058(3). Seitdem werden alle Stichproben nahe einer Nullstelle (gut 1 %) doppelt genau nachgerechnet. Sauberer wäre es, $n=w\,e$ direkt abzuleiten, dann entstehen die großen Terme gar nicht.
Dafür müsste man in der Matrix die eine Richtung abspalten, in der die Determinante null wird.

**Größe und Vorzeichen** (*Abschätzung*, kein Beweis): $\ell'$ und $e-E$ sind Summen über viele Plätze und schwanken wie $\sqrt N$. Das Rauschen von $b$ wächst dann wie $N$, also wie $b$ selbst. Das von $H$ enthält $\ell'^2(e-E)$ und wächst bis zu $N^{3/2}$, relativ zu $H$ also bis zu $\sqrt N$. Dazu kommt für beide der Faktor
$1/\langle s\rangle$. Mit $n$ unabhängigen Stichproben:
$$\frac{\delta b}{b}\sim\frac{1}{\langle s\rangle\sqrt n},\qquad\frac{\delta H}{H}\sim\frac{\sqrt N}{\langle s\rangle\sqrt n}.$$

### 10.6 Vergleich mit den Tests

Alle Zahlen erzeugt `code/feldfaktor_genauigkeit.py` (die Teile zu 12×12 brauchen die Rohdaten).

**Satz 3 und 4, exakt nachgerechnet** (Ring mit 8 Plätzen, 3+3 Elektronen, $U=8$, $\rho=0.1937403$):

| $\tau$ | $\rho^*$ aus der Energie | nach Satz 3 | Fehler $\rho_a$ | Fehler $\rho^*$ | Schranke |
|---|---|---|---|---|---|
| 0.25 | 0.193783 | 0.193783 | $2.0\cdot10^{-3}$ | $4.2\cdot10^{-5}$ | $2.2\cdot10^{-3}$ |
| 0.5 | 0.193748 | 0.193748 | $2.0\cdot10^{-4}$ | $7.3\cdot10^{-6}$ | $3.4\cdot10^{-4}$ |
| 1 | 0.193741 | 0.193741 | $8.8\cdot10^{-6}$ | $2.7\cdot10^{-7}$ | $1.3\cdot10^{-5}$ |
| 2 | 0.193740 | 0.193740 | $2.7\cdot10^{-7}$ | $4.7\cdot10^{-10}$ | $2.3\cdot10^{-8}$ |

Formel und Rechnung stimmen überein, und der Fehler von $\rho^*$ fällt etwa doppelt so schnell.

**Satz 5** (dasselbe System, Zustand mit und ohne Feld künstlich um $\eta$ gestört):

| $\eta$ | Fehler $\rho_a$ | Fehler $\rho^*$ |
|---|---|---|
| 0.1 | $-2.2\cdot10^{-3}$ | $4.4\cdot10^{-3}$ |
| 0.03 | $-2.6\cdot10^{-4}$ | $6.0\cdot10^{-4}$ |
| 0.01 | $-4.9\cdot10^{-5}$ | $7.0\cdot10^{-5}$ |
| 0.003 | $-1.1\cdot10^{-5}$ | $6.3\cdot10^{-6}$ |
| 0.001 | $-3.2\cdot10^{-6}$ | $7.0\cdot10^{-7}$ |

Von $\eta=0.01$ auf 0.001 fällt der Fehler von $\rho^*$ auf ein Hundertstel, der von $\rho_a$ nur auf ein Fünfzehntel, am Ende nur noch im Verhältnis von $\eta$. Für $\eta\ge0.01$ ist $\rho^*$ in diesem Beispiel sogar schlechter als $\rho_a$. Die Einschränkung zu Satz 5 ist also ernst gemeint.

**4×4 gegen exakt** (wirksame Zeit wie in Satz 4 eingesetzt; $\Delta_n$ und $p_n$ aus dem exakten Stromspektrum, in Energiefenster zusammengefasst):

| Zustand | wirksame Zeit | Fehler $\rho_a$: gemessen / Satz 4 | Fehler $\rho^*$: gemessen / Satz 4 | Schranke |
|---|---|---|---|---|
| Xu, $\tau$ 0.25 | 0.35 | 0.036 / 0.029 | 0.017(1) / 0.012 | 0.023 |
| Xu, $\tau$ 0.5 | 0.43 | 0.033 / 0.025 | 0.016(1) / 0.010 | 0.018 |
| Xu, $\tau$ 0.5, 12 Schritte | 0.49 | 0.030 / 0.023 | 0.013(1) / 0.008 | 0.015 |
| Xu, $\tau$ 0.75 | 0.68 | 0.019 / 0.017 | 0.009(2) / 0.005 | 0.009 |
| Xu, $\tau$ 1 | 0.93 | 0.012 / 0.012 | 0.004(2) / 0.003 | 0.005 |
| Hg, $\tau$ 0.25 | 0.33 | 0.011 / 0.007 | 0.0025(7) / 0.0009 | 0.0023 |
| Hg, $\tau$ 0.5 | 0.44 | 0.006 / 0.004 | 0.0002(6) / 0.0005 | 0.0011 |
| Hg, $\tau$ 1 | 0.86 | −0.001 / 0.001 | −0.0001(5) / 0.0000 | 0.0001 |

- Der Verlauf stimmt, und alle Werte liegen im Rahmen ihres Fehlers unter der Schranke.
- Bei kurzer Zeit ist der wirkliche Fehler etwa anderthalbmal so groß wie im idealen Fall. Das muss nicht überraschen: Satz 4 setzt $\psi=\Psi_0$ ohne Feld und unendlich feine Zeitschritte voraus. Beides ist bei kurzer Zeit am schlechtesten erfüllt.
- Dass der Fehler von $\rho^*$ zwischen $\tau=0.25$ und 0.5 kaum fällt, liegt an den fast gleichen wirksamen Zeiten.

**Ausreißer** (Einzelwerte vom 12×12, Exponent $\alpha$ in $P(|h|>t)\sim t^{-\alpha}$ aus den größten 0.5 % der Werte):

| Lauf | Gewicht | erwartet | $H$ | $b$ |
|---|---|---|---|---|
| ungepaart, $\tau$ 0.375 | reell | 2 | **2.1(1)** | **2.2(1)** |
| gepaart, $\tau$ 0.35, `--phase` | komplex | 3 | 6.8(6) | **3.4(3)** |

Drei der vier Exponenten passen. Beim vierten sind die Werte noch harmloser als erwartet: Dort sind nur 1.5 % der Gewichte negativ, Nullstellen kommen kaum vor, und die Messung sieht den eigentlichen Ausläufer vermutlich noch gar nicht.

**Fehlerfortpflanzung und Verschiebung** (12×12):

| Lauf | Fehler von $\rho^*$: Jackknife / Formel | davon aus $H$ | Verschiebung |
|---|---|---|---|
| ungepaart, 3 Blöcke | 0.0031 / 0.0031 | 0.0029 | −0.0001 |
| ungepaart, 1 Block | 0.0063 / 0.0063 | 0.0057 | −0.0005 |
| gepaart, $\tau$ 0.35 | 0.0023 / 0.0024 | 0.0023 | −0.0001 |
| gepaart, $\tau$ 0.5 | 0.051 / 0.055 | 0.052 | **−0.032** |

(Alle vier Läufe stammen aus der Zeit vor der Nachrechnung in doppelter Genauigkeit. Die ungepaarten Fehler enthalten deshalb vermutlich noch Rundungsrauschen.)

Fast das ganze Rauschen kommt aus $H$, wie in 10.5 vermutet. In der letzten Zeile ist die Verschiebung so groß wie der Wert selbst: Dieser Lauf ist unbrauchbar, und deshalb haben wir ihn abgebrochen.

**Größe:** Das relative Rauschen von $H$ pro Stichprobe wächst vom 4×4 ($\tau$ 0.5) zum 12×12 (ungepaart) auf das 2.9-Fache. $\sqrt{144/16}=3$ passt dazu. Rechnet man auch das schlechtere Vorzeichen ein, hätte man allerdings 4.9 erwartet. Die Abschätzung taugt also nur für die Größenordnung.

### 10.7 Was bewiesen ist und was nicht

| Aussage | Status |
|---|---|
| Formeln für $K,b,H$ und den Schätzer | bewiesen, auf $10^{-8}$ geprüft |
| $\rho^*$ ist innerhalb des Ansatzes die beste Wahl von $g$ | bewiesen |
| $\rho^*\ge\rho$ und Fehler $=\Lambda\sin^2\theta/4N$ | bewiesen, **aber nur** für einen ohne Feld exakten Zustand |
| Fehler von $\rho^*$ quadratisch, von $\rho_a$ linear | bewiesen, nützt nur bei kleinen Fehlern |
| Ausreißer-Exponenten 2 (reell) und 3 (komplex) | hergeleitet unter der Annahme glatter Dichte, im Wesentlichen bestätigt |
| Wachstum des Rauschens mit $\sqrt N$ | Abschätzung |
| **Größe des Restfehlers auf 12×12** | **offen.** Man bräuchte die weichste Feder dort. Auf größeren Gittern liegt sie vermutlich tiefer, dann wäre bei gleicher Zeit der Fehler größer |

Die letzte Zeile ist die wichtigste. Sie lässt sich von innen angehen: Fällt $\rho^*$ mit der Projektionszeit noch, ist der Restfehler nicht vernachlässigbar. Mehr dazu in Abschnitt 11.

---

## 11. Wie viel fehlt noch? Zwei Faktoren statt einem

### 11.1 Warum ein Faktor nicht reicht

Ein gemeinsamer Faktor zieht an allen Federn gleich. Die harten sind nach kurzer Zeit schon richtig gedehnt, die weichen nicht. Zieht man stärker, damit die weichen nachkommen, überdehnt man die harten. Der beste Faktor ist ein Kompromiss.

Eine Vorzeichen-Strafe im Training hilft hier nicht. Auf 4×4 haben wir sie geprüft ($\tau=1$, Xu): Bei gleichem Vorzeichen (0.70) sind Energie und $\rho^*$ mit Strafe dieselben wie bei $\tau=0.75$ ohne (0.065(2) gegen 0.067(2)). Die Strafe verkürzt nur die *wirksame* Projektionszeit. Genau die brauchen die weichen
Federn aber.

### 11.2 Die Idee: früh und spät getrennt

Das Feld wirkt in jedem Schritt der Projektion. Es ist aber nicht egal, *wann* es zieht:

- **Zieht es früh,** folgt danach noch viel Projektion. Sie dämpft die Auslenkung der harten Federn wieder weg. Übrig bleiben vor allem die weichen.
- **Zieht es spät,** bleiben alle Federn ausgelenkt.

Mit zwei Faktoren, $g_\text{früh}$ und $g_\text{spät}$, lässt sich das mischen. Die weichen Federn bekommen gezielt mehr.

![Dehnung der Federn](fig/zwei_faktoren.png){width=78%}

*Ideale Projektion mit wirksamer Zeit 0.43, exakte Federn vom 4×4 (Xu, in Energiefenster zusammengefasst). Punktgröße: Beitrag der Feder zu $\Lambda$. Schwarz: richtige Dehnung. Mit einem Faktor (1.26) erreicht die weichste Feder 46 % ihrer Dehnung, mit zweien (früh 3.6, spät 0.6) 70 %.*

### 11.3 Streng

**Satz 7 (mehrere Faktoren).** Seien $\chi_1,\dots,\chi_m$ die Reaktionen auf $m$ getrennte Faktoren, $b_k$ und $H_{kl}$ die zugehörigen Ableitungen, $H$ positiv definit. Der beste Wert ist $4N\rho^*_m=K-b^{\mathsf T}H^{-1}b$. Für $\psi=\Psi_0$ gilt
$$\rho^*_m-\rho=\frac{\Lambda}{4N}\sin^2\theta_m,$$
wobei $\theta_m$ der Winkel in der Energie-Metrik zwischen $\chi_0$ und dem von $\chi_1,\dots,\chi_m$ aufgespannten *Raum* ist. Zusätzliche Faktoren können den Fehler nie vergrößern.

*Beweis.* Das Minimum über $g$ ist die orthogonale Projektion von $\chi_0$ auf den Raum; sonst wie Satz 3. Ein größerer Raum hat keinen größeren Abstand. $\square$

**Satz 8 (Zeitabschnitte).** Wirkt das Feld nur, solange zwischen $s_1$ und $s_2$ an Projektionszeit noch *folgt*, dann ist die Dehnung bei idealer Projektion
$$f_n=e^{-s_1\Delta_n}-e^{-s_2\Delta_n}.$$
Bei endlich vielen verschiedenen $\Delta_n$ und genügend vielen Zeitabschnitten wird $\rho^*_m$ **exakt, für jede Projektionszeit $\tau>0$**.

*Beweis.* Das Integral aus Satz 4 läuft nur über den Abschnitt. Die Funktionen $e^{-s\Delta_n}$ sind auf $[0,\tau]$ linear unabhängig. Bei genügend feiner Teilung hat die Matrix der $f_n$ deshalb vollen Rang, und der Raum enthält $\chi_0$. $\square$

Das klingt besser, als es ist. Bei kurzer Zeit sind sich die Abschnitte sehr ähnlich, $H$ ist dann fast singulär, und das Rauschen explodiert. In der Praxis zahlt man für jeden weiteren Faktor mit Statistik. Wie es im Idealfall aussieht (4×4, Xu, Restfehler von $\rho$):

| wirksame Zeit | ein Faktor | zwei | vier |
|---|---|---|---|
| 0.37 | 0.0112 | 0.0045 | 0.0004 |
| 0.43 | 0.0097 | 0.0038 | 0.0003 |
| 0.56 | 0.0070 | 0.0025 | 0.0001 |
| 0.68 | 0.0052 | 0.0017 | 0.0001 |
| 0.93 | 0.0030 | 0.0007 | 0.0000 |

**Zwei Faktoren bei der Zeit 0.43 sind so gut wie einer bei etwa 0.8,** aber ohne Verlust beim Vorzeichen.

### 11.4 Der Test auf 4×4

Ausgewertet sind dieselben Stichproben wie in Abschnitt 6. Der Schritt $j$ von $n$ zählt mit dem Gewicht $1-j/n$ zu „früh“ und mit $j/n$ zu „spät“. In Klammern der Wert mit Kreuzprobe (Faktoren aus der einen Hälfte der Daten, $\rho$ aus der anderen).

| | Stichproben | ein Faktor | früh + spät | $g_\text{früh}$ / $g_\text{spät}$ | exakt |
|---|---|---|---|---|---|
| **Xu, $\tau$ 0.25** | 1.15 Mio. | 0.0773(4) | **0.0695(11)** (0.0696(11)) | 6.6 / 0.3 | 0.0588 |
| **Hg, $\tau$ 0.25** | 1.15 Mio. | 0.2028(3) | **0.2009(5)** (0.2009(5)) | 4.7 / 0.5 | 0.1999 |
| Xu, $\tau$ 0.5 | 0.15 Mio. | 0.0752(14) | 0.0647(56) (0.0672(73)) | 6.5 / 0.0 | 0.0588 |
| Hg, $\tau$ 0.5 | 0.15 Mio. | 0.2001(6) | 0.1982(30) (0.2023(120)) | 4.6 / 0.3 | 0.1999 |

- **Die Größe des Effekts stimmt:** Bei Xu, $\tau=0.25$ sagt das Modell 0.007 weniger voraus, gemessen sind 0.008(1).
- **Der Fehler verschwindet aber nicht.** Zwei Faktoren holen bei Xu 42 % des Fehlers zurück, bei Hg etwa zwei Drittel. Drei oder vier Zeitabschnitte ändern bei Xu nichts mehr (0.069(1)). Der Rest kommt also nicht von der *Dehnung* der Federn, sondern vom Ansatz selbst: Der Zustand ohne Feld ist nicht exakt (Satz 5), und
  der Projektor kann manche Reaktionen gar nicht darstellen.

### 11.5 Der Restfehler auf 12×12

Für den gepaarten Zustand am Xu-Punkt geben drei Projektionszeiten mit *einem* Faktor (nur Blöcke mit richtiger Teilchenzahl, 126):

| $\tau$ | wirksame Zeit | Vorzeichen | bisher | bester Faktor |
|---|---|---|---|---|
| 0.35 | 0.42 | 1.0 | 0.0707(2) | 0.057(2) |
| 0.42 | 0.51 | 0.67 | 0.0679(3) | 0.061(3) |
| 0.46 | 0.56 | 0.52 | 0.0651(5) | 0.056(6) |

Gewichtet gemittelt sind das 0.058(1), ohne erkennbaren Trend. Fehlt noch weiche Reaktion? Mit **zwei Faktoren** bei $\tau=0.35$:

| Rand | ein Faktor | zwei Faktoren | Unterschied | $g_\text{früh}$ / $g_\text{spät}$ |
|---|---|---|---|---|
| periodisch | 0.054(3) | 0.054(4) | −0.0004(8) | 1.6(4) / 1.13(9) |
| antiperiodisch | 0.060(3) | 0.060(3) | −0.0001(3) | 1.4(3) / 1.12(8) |
| gemischt | 0.057(3) | 0.057(3) | −0.0006(8) | 1.6(3) / 1.03(9) |
| **zusammen** | **0.0573(16)** | **0.0569(19)** | **−0.0004(4)** | 1.5(2) / 1.08(5) |

Vorab hatten wir festgelegt: Liegt der Unterschied unter 0.003, fehlt wenig weiche Reaktion, und eine viel längere Projektion würde nicht viel ändern. **Das ist der Fall.** Auf dem 4×4 war der Effekt zwanzigmal so groß. Eine frühere Schätzung, die den Fehler vom 4×4 übertrug, ergab 0.045–0.058; der untere Teil dieses
Bereichs ist damit unwahrscheinlich.

Warum so wenig? Der Zustand ist gepaart, der auf 4×4 nicht. Paare könnten die weichen Anregungen unterdrücken. Der Vergleich mit dem ungepaarten 12×12 ist noch zu verrauscht: Unterschied −0.014(14).

**Was der Test nicht sieht:** Federn weit unter 0.5 $t$, die sich in so kurzer Zeit gar nicht dehnen, und Fehler des Zustands *ohne* Feld (Satz 5). Er ist ein Indiz, kein Beweis.

**Im Programm:** `--rho_fac2` statt `--rho_fac` (gepaarte Zustände ohne Teilchenzahlprojektion), Auswertung mit `fac2_ana.py -w`. Geprüft an einem Ring mit 4 Plätzen und zwei Zeitschritten gegen die Summe über alle 65 536 Konfigurationen, Abweichung höchstens $2\cdot10^{-7}$ (`code/test_rho_factors_n.py`).

---

## 12. Weitere Proben: Wo der Faktor reicht und wo nicht

### 12.1 Exaktes 4×4 über mehrere Ränder

Ein einziger Rand kann täuschen. Deshalb derselbe Vergleich an allgemeinen Twists (7+7 Elektronen, $U=8$, je drei Läufe):

| | wirksame Zeit | bisher | ein Faktor | exakt |
|---|---|---|---|---|
| **Xu**, Mittel aus 5 Twists | kurz | 0.069 | **0.0567(7)** | 0.0442 |
| | lang | 0.055 | **0.0479(28)** | |
| **Hg**, Mittel aus 3 Twists | kurz | 0.122 | **0.1074(5)** | 0.0920 |
| | lang | 0.105 | **0.0981(24)** | |

- **Im Mittel halbiert der Faktor den Fehler etwa.** Übrig bleiben bei kurzer Projektion 28 % (Xu) und 17 % (Hg), bei langer 8(6) % und 7(3) %.
- **An einzelnen Twists sieht es anders aus.** Meist liegt $\rho^*$ zu hoch, manchmal um ein Mehrfaches (Hg 0.029 statt 0.005, Xu 0.095 statt 0.045). An einem Twist liegt es zu *tief* (0.035 statt 0.055), und dort verschlechtert der Faktor das Ergebnis. $\rho^*$ ist keine obere Schranke (Abschnitt 7).

### 12.2 Zwei Modelle ohne Vorzeichenproblem

Hier kann man lang projizieren und kennt die Antwort (8×8, ein Faktor):

| wirksame Zeit | Anziehung $U=-4$, Dotierung 1/8 | Mott-Isolator, $U=8$, halbe Füllung |
|---|---|---|
| 0.42 | 0.1651(4) | 0.0303(6), mit zwei Faktoren 0.0165(1) |
| 1.0 | 0.159(2) | 0.009(5) |
| 2.0 | 0.164(11) | −0.001(5) |
| **erwartet** | **0.157(4)** (DQMC) | **etwa 0** |

- Der **Supraleiter** stimmt schon nach kurzer Zeit auf etwa 5 %.
- Der **Isolator** nicht: Nach kurzer Zeit zeigt er eine Steifigkeit, die es nicht gibt, auch mit zwei Faktoren. Erst die Projektion bringt sie weg. Starke Abstoßung ist also der schwierige Fall, und der dotierte Mott-Isolator liegt dazwischen.

### 12.3 Längere Projektion auf 8×8

Ungepaart, 28+28 Elektronen, ein Faktor:

| | wirksame Zeit 0.42 | 0.70 |
|---|---|---|
| Hg | 0.1246(7) | 0.094(7) |
| Xu | 0.0620(5) | 0.055(3) |

Bei Hg fällt $\rho^*$ mit der Projektionszeit noch deutlich, bei Xu um rund 10 %. Zwei Faktoren bei kurzer Zeit sagen das nicht zuverlässig voraus: Bei Xu ändern sie nichts, bei Hg sind sie zu verrauscht. Noch längere Zeiten scheitern am Vorzeichen.

> **Fazit:** Unsere $\rho^*$ auf großen Gittern sind eher obere Werte. Wie viel noch fehlt, hängt vom System ab: beim gepaarten Zustand (12.4) wohl um 10 %, beim ungepaarten Hg-Zustand eher mehr.

### 12.4 Gepaarter Zustand: vier Projektionszeiten

Der wichtigste Fall ist der gepaarte Zustand. Gerechnet ist er bei $t'=t''=0$ auf 8×8 (56 Elektronen, $U=8$), an jeder Zeit neu trainiert, Mittel aus drei Rändern:

| wirksame Zeit | bisher | ein Faktor |
|---|---|---|
| 0.42 | 0.0787(1) | 0.0685(3) |
| 0.53 | 0.0731(1) | 0.0680(7) |
| 0.64 | 0.0704(3) | 0.0637(19) |
| 0.74 | 0.0657(9) | 0.054(8) |

- **Ohne Faktor** fällt $\rho$ stetig, **mit Faktor** viel langsamer. Der Faktor nimmt also einen großen Teil der längeren Projektion vorweg.
- **Verlängert auf unendliche Zeit** ($\rho_\infty+a\,e^{-bt}$, $b$ zwischen 1.5 und 5) ergeben sich mit Faktor 0.059 bis 0.065, je nach $b$, mit Fehlern von 0.004 bis 0.002.
- **Vorab hatten wir festgelegt:** Bis 0.045 würde die Projektion den Abstand zur Cellular DMFT (0.033–0.040) erklären, ab 0.055 nicht. **Sie erklärt ihn nicht.** Der Wert passt dagegen zur DCA (0.060–0.064).

**Vorbehalte:** Sehr weiche Federn, die sich bis zur Zeit 0.74 kaum rühren, sieht auch diese Verlängerung nicht. Und 8×8 ist kein unendlicher Kristall.

---

## 13. Wie stark ist die gelernte Paarung?

Der Faktor ändert die Steifigkeit, nicht den Zustand. Ob der Zustand gepaart ist und was die Paarung an Energie bringt, muss man getrennt fragen.

**Größe.** Ein gemeinsames Maß ist die Paaramplitude pro Bindung. In der DMFT ist das $\langle cc\rangle$ direkt, in VAFQMC $\sqrt{P_d/8}$ aus der Paarkorrelation $P_d$ bei großem Abstand (Dotierung 1/8):

| | VAFQMC 12×12, $\tau=0.35$ | Cellular DMFT 16 / 24 | DCA 16 |
|---|---|---|---|
| Hg | 0.025 | 0.024 / 0.021 | 0.023 |
| Xu-Punkt | 0.025 (0.020 bei $\tau=0.5$) | 0.025 / 0.021 | 0.025 |

Die Übereinstimmung ist überraschend gut. Auf einem endlichen Gitter fällt $P_d$ allerdings eher zu groß aus. **Paarung und Steifigkeit gehen nicht zusammen:** Hg und Xu-Punkt sind gleich stark gepaart, Hg ist aber in allen drei Methoden deutlich steifer.

**Energie.** Dabei gibt es eine Falle. Ein gepaarter Zustand kann einem Twist nur in Schritten folgen, weil Paare die doppelte Phase sehen. An den meisten Twists bleibt deshalb ein kleiner **Dauerstrom** übrig. Er kostet $2\rho A^2$ pro Platz und macht die Paarung zu Unrecht teuer. Fair ist:

- *Gepaart* nur an den Rändern ohne Dauerstrom rechnen: periodisch, antiperiodisch und gemischt.
- *Ungepaart* über allgemeine Twists mitteln und den Schaleneffekt freier Elektronen abziehen.

Die Regel haben wir festgelegt, bevor der Xu-Punkt gemessen war.

| 12×12, $\tau=0.35$ | Gewinn durch Paarung pro Platz ($t$) | ohne Korrektur des Schaleneffekts |
|---|---|---|
| Xu-Punkt | **0.0029(11)** | 0.0030(6) |
| Hg | **0.0036(26)** | 0.0054(26) |

Am Xu-Punkt passt das zu den 0.0026(7) aus [ergebnisse_xu_punkt.md](ergebnisse_xu_punkt.md). Für Hg ist der Gewinn positiv, aber mit 1.4 Standardabweichungen nicht gesichert.

---

## 14. Haben echte Kuprate mehr weiche Federn?

Die Federn sind keine Erfindung der Rechnung. Es sind die Anregungen, die Licht im Material auslöst: harte (Doppelbesetzung, um 8 $t$) und weiche (Löcher, die sich durch die geordneten Spins bewegen, bis zu wenigen $t$). Man kann sie also messen. Van Heumen et al. (2007) geben für optimal dotiertes Hg1201 eine Tabelle
der Absorptionsbänder an. In unseren Einheiten (`code/optik_federn.py`):

| Gewicht unterhalb von 1 eV (2.2 $t$) | supraleitend | in weichen Federn | zusammen |
|---|---|---|---|
| Hg1201, gemessen | 0.041 | **0.048** | 0.089 |
| Modell, 4×4 exakt (Xu, bis 2 $t$) | 0.059 | 0.027 | 0.086 |

Die Summe ist fast gleich, aber im Material steckt mehr davon in weichen Federn. Setzt man die gemessenen Bänder in die Formeln aus Abschnitt 10 und 11 ein (wirksame Zeit 0.42, dazu die harten Federn des Modells), müssten zwei Faktoren den Wert um 0.005 bis 0.009 senken. Gemessen haben wir auf 12×12 −0.0004(4).

**Daraus folgt:** Hätte unser gepaarter Zustand so viele weiche Federn wie Hg1201, hätten wir es gesehen. Das spricht dafür, dass ein Teil der zu großen Steifigkeit am *Modell* liegt und nicht am Verfahren. Gitterschwingungen, Unordnung und die Abstoßung zwischen Nachbarn fehlen darin.

**Vorbehalte:** Die Bänder sind bei Raumtemperatur angepasst. Wie sich das nicht supraleitende Drude-Gewicht verteilt, ist eine Annahme; ohne sie bleiben −0.005. Und der Xu-Punkt ist nicht Hg1201.

---

## 15. Was davon ist bekannt?

Eine kurze Suche am 25.12.2026 (Zusammenfassungen, nicht die ganzen Arbeiten; vollständige Angaben in [literatur.md](literatur.md)). Dass wir etwas nicht gefunden haben, heißt nicht, dass es das nicht gibt.

| Baustein | nächste Verwandte |
|---|---|
| Der Zustand braucht Parameter, die nur im Feld wirken | S. Tamura, H. Yokoyama, JPSJ 84, 064707 (2015), arXiv:1502.04799: optimierte Phase, sonst falsches Drude-Gewicht; davor A. J. Millis, S. N. Coppersmith, PRB 43, 13770 (1991) |
| Der Strom ist in erster Ordnung falsch, man braucht den Reaktionsterm | H. Lange, Programm `fNQS_twists` (GitHub), für neuronale Zustände |
| Antwort auf ein Feld aus Stichproben ohne Feld | R. Gaudoin, J. M. Pitarke, PRB 81, 245116 (2010), arXiv:0907.0879 (Diffusions-Monte-Carlo); B. Mussard et al. (2018), arXiv:1705.09813 |
| Viele Zeitabschnitte als Raum von Reaktionen | N. S. Blunt, A. Alavi, G. H. Booth, PRL 115, 050603 (2015), arXiv:1409.2420 (Krylov-Vektoren, Spektren) |
| Bestes $g$ als Minimum einer Parabel | Variationsprinzip von E. A. Hylleraas, Z. Phys. 65, 209 (1930) |
| Starre Schranke | A. Paramekanti, N. Trivedi, M. Randeria, PRB 57, 11639 (1998) |
| Ausreißer nahe Nullstellen | J. R. Trail, PRE 77, 016703 (2008); H. Shi, S. Zhang, PRE 93, 033303 (2016); Z.-Q. Wan, S. Zhang, PRE 112, 065309 (2025) |
| Optik von Hg1201 | E. van Heumen et al., PRB 75, 054522 (2007) |

Nicht gefunden: ein freier Faktor auf dem Feld im VAFQMC-Projektor, getrennte Faktoren für früh und spät als Ersatz für längere Projektion, und die Fehlerformel „Streuung der Dehnungen“.

---

## Anhang: Dateien

| Datei | Zweck |
|---|---|
| `code/vafqmc_par.py --rho_a --rho_fac`, `--rho_fac2` | Messung mit einem und mit zwei Faktoren |
| `code/vafqmc_rho.py` (`make_rho_factor`), `code/vafqmc_nambu.py` (`make_rho_factor_n`) | die Schätzer, ungepaart und gepaart |
| `code/fac_ana.py`, `code/fac2_ana.py`, `code/proj8_ana.py` | Auswertung mehrerer Läufe, Verlängerung aus Abschnitt 12.4 |
| `code/field_response.py`, `field_response_ana.py` | viele Parameter auf einmal |
| `code/tail_error.py`, `code/test_allflip.py` | Fehlerbalken bei Ausreißern, Prüfung von `--allflip` |
| `code/test_field_response.py`, `test_rho_factors.py`, `test_rho_factor_n.py`, `test_rho_factors_n.py` | exakte Tests |
| `code/feldfaktor_genauigkeit.py` | Zahlen zu Abschnitt 10.6 |
| `code/optik_federn.py` | Vergleich mit der Optik, Abschnitt 14 |
| `code/fig_feldfaktor.py`, `code/fig_zwei_faktoren.py` | Abbildungen (Zahlen aus `code/ref/feldfaktor.json`) |
