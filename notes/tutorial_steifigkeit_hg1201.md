# Phasensteifigkeit des Hg1201-Hubbard-Modells mit neuronalen Quantenzuständen

Stand 8.12.2026. Zusammenfassung des Projekts „T_c von Hg1201“: Was wir gemessen haben,
wie belastbar es ist, und was sich daraus für T_c sagen lässt – und was nicht. Rohdaten und Protokoll: `notes/projekt_hg1201.md`, `data/nqs/`.

---

## 1. Die Kette und ihre Glieder

Die Idee ist eine Abschätzungskette, keine kontrollierte Rechnung:

$$T_c \;=\; c\cdot\rho_s(0)\cdot t .$$

- $\rho_s(0)$ ist die Phasensteifigkeit des Grundzustands (in Einheiten von $t$), berechnet im Einband-Hubbard-Modell mit Parametern aus ab-initio-Rechnungen.
- $c$ übersetzt die Steifigkeit bei $T=0$ in eine Übergangstemperatur. In 2D ist der Übergang vom Kosterlitz–Thouless-Typ:
  $T_c$ liegt dort, wo $\rho_s(T)$ die Gerade $2T/\pi$ schneidet. $c$ hängt also davon ab, wie schnell $\rho_s(T)$ mit der Temperatur abnimmt.

Das erste Glied ist mit unserem Werkzeug (neuronale Quantenzustände, NQS) zugänglich, das zweite nur teilweise (Abschnitt 10).

## 2. Das Modell

$$H=-\sum_{\langle ij\rangle\sigma}t_{ij}\,e^{i\phi_{ij}}c^\dagger_{i\sigma}c_{j\sigma}+U\sum_i n_{i\uparrow}n_{i\downarrow}$$

mit nächsten ($t$), übernächsten ($t'$, diagonal) und drittnächsten Nachbarn ($t''$, zwei Plätze entlang der Achse).

| Größe | Wert | Herkunft |
|---|---|---|
| $t$ | 0,461 eV (5350 K) | eigenes PBE + Wannier90, Einband $d_{x^2-y^2}$; stimmt mit cGW (Hirayama et al. 2018) überein |
| $t'/t$ | −0,19 | eigenes PBE, stabil über alle Energiefenster (cGW: −0,26, GWA: −0,16) |
| $t''/t$ | +0,18 | eigenes PBE |
| $U/t$ | 8 | gerundet aus cGW $U/t\approx8{,}6$ (Hirayama) |
| Füllung | $n=0{,}86$ (12×6: 31+31) bzw. 0,844 (16×8: 54+54) | Lochdotierung ≈ 0,15, nahe optimal |

Zum Vergleich rechnen wir das Modell mit $t'=t''=0$ („t′=0“). Für dieses Modell finden AFQMC und DMRG in der Literatur Streifen ohne Supraleitung
(Xu et al., Science 2024), für $t'\approx-0{,}2$ dagegen Supraleitung, die mit Streifen koexistiert.

## 3. Steifigkeit aus einem Twist

Ein homogenes Vektorpotential $A$ entlang $x$ (Peierls-Phase $e^{iA}$ auf jeder $x$-Komponente einer Bindung) entspricht einem Fluss $L_xA$ durch den Torus.
Für einen Supraleiter wächst die Grundzustandsenergie quadratisch:

$$E(A)-E(0)=2N\rho\,A^2\qquad\Rightarrow\qquad \rho=\frac{E(A)-E(0)}{2NA^2}.$$

$A$ ist die Elektronenphase, die Paarphase ist $2A$. In dieser Konvention ist $\rho$ genau die Phasensteifigkeit $J$, die man experimentell aus der
Eindringtiefe $\lambda_{ab}$ erhält, und das KT-Kriterium lautet $\rho_s(T_c)=2T_c/\pi$.

**Obere Schranke.** Hält man den Zustand fest und dreht nur die Phasen („frozen“), steigt die Energie um den diamagnetischen Term:
$\rho\le-\sum_b D_b^2\langle h_b\rangle/(4N)$, mit $D_b$ der $x$-Komponente der Bindung $b$. Die Relaxation des Zustands senkt $\rho$ darunter.
Für Hg auf 12×6 liegt die Schranke bei 0,206.

**Drude-Gewicht oder Suprafluiddichte?** Auf einem endlichen Gitter misst die Krümmung das Drude-Gewicht $D$. Ein Metall hat ebenfalls $D\neq0$; nur in
einem Supraleiter gilt $D=\rho_s$. Ohne Nachweis der Supraleitung sind unsere Werte daher obere Schranken für $\rho_s$ (Abschnitt 8).

**Zweiter Schätzer: der Strom.** Nach Hellmann–Feynman ist $dE/dA=\langle\partial H/\partial A\rangle=\langle J\rangle$. Bei quadratischem $E(A)$ folgt

$$\rho_{\rm Strom}=\frac{\langle J\rangle}{4NA}.$$

Das gilt auch für einen Variationszustand, solange er bezüglich aller Parameter optimiert ist ($\partial E/\partial\theta=0$). Vorteile gegenüber der
Energiedifferenz: Man braucht nur einen Zustand statt zwei getrennt trainierter, und der Fehler wächst wie $1/A$ statt $1/A^2$.
Bei U=0 liefert der Operator exakt $dE/dA$ (4×4-Test: 3,09705).

## 4. Der Ansatz und das Training

- **NQS:** Transformer mit Paarteil („SBP“, Nachbau von arXiv:2608.12465), $d=32$, 4 Schichten, 4 Köpfe, 36 000 (12×6) bzw. 43 000 (16×8) Parameter;
  komplexer Backflow (`--cy`), weil der Twist komplexe Amplituden verlangt. Ohne `--cy` ist das Hg-Modell im Twist unbrauchbar (verdrillte Zustände
  schlechter als eingefrorene).
- **Optimierung:** MinSR/SPRING, 4096 Samples pro Schritt; zum Schluss eine **abklingende Lernrate** (0,02 → 0,002 über 100 Schritte).
  Sie senkt die Energien um ~0,1, ändert $\rho$ aber nicht (Hg 12×6: 0,145 → 0,151).
- **Auswertung:** Nur die abschließende Auswertung mit eigenen Samples zählt (262 144 Samples, Fehler aus Blocking), nie das Trainingsminimum.
- **Schemata:** *vorwärts* (Zustand bei A=0 trainieren, dann bei A weitertrainieren) und *rückwärts* (kalt im Twist starten, dann bei A=0 und bei A
  nachtrainieren). Auf 12×6 bei t′=0 liefern beide dasselbe $\rho$: 0,081(4) vorwärts, 0,077(4) rückwärts – obwohl die absoluten Energien
  der Trainingslinien um bis zu 0,18 auseinanderliegen. Ein Energievorteil des Kaltstarts im Twist besteht nicht.
- **Rechenzeit:** 16×8 Hg: 269 s/Schritt auf der GTX 1070 Ti, 28 s auf einer gemieteten RTX 5090 (Chunks 256/1024).

## 5. Prüfungen gegen exakte Ergebnisse

| Test | NQS | Referenz | Abweichung |
|---|---|---|---|
| Attraktives Modell U=−4, 8×8, n=1/2 | 0,137(6) | DQMC 0,135(2) | +1 % |
| Attraktives Modell U=−4, 8×8, n=7/8 | 0,163(5) | DQMC 0,157(4) | +4(4) % |
| Repulsiv U=8, 4×4, 5+5 | 0,142 | ED 0,133 | +5–7 % |
| Halbfüllung U=8, 4×4 (Mott-Isolator) | −0,017(4) | ED −0,019 | Schranke 0,117: mehr als 100 % Relaxation korrekt erfasst |

Der letzte Test ist wichtig: Er zeigt, dass der Ansatz eine Relaxation weit unter die diamagnetische Schranke darstellen kann, obwohl seine absolute
Energie dort 3 % neben der ED liegt.

## 6. Ergebnisse auf 12×6 (U=8, 31+31)

| Modell | Schema | $\rho_x$ | Schranke | Relaxation |
|---|---|---|---|---|
| t′=0 | vorwärts, feste Lernrate | 0,075(4) | 0,147 | 49 % |
| t′=0 | rückwärts, abklingend | 0,077(4) | 0,141 | 45 % |
| t′=0 | vorwärts, abklingend | 0,081(4) | 0,147 | 45 % |
| Hg | vorwärts, feste Lernrate | 0,145(5) | 0,206 | 30 % |
| Hg | vorwärts, abklingend | **0,151(4)** | 0,206 | 27 % |

**Die Tangentialmethode** (lineare Antwort im Parameterraum des Netzes um den Zustand bei A=0) erfasst nur ~5 % dieser Relaxation, aus beiden Richtungen.
Mit großen Unterräumen fällt $\rho$ zwar auf den Trainingssamples bis ~0,07, aber die Testsamples zeigen, dass das Überanpassung an das Rauschen ist
(8192 Samples gegen 36 000 Parameter). Die trainierten Twist-Zustände sind im Parameterraum nichtlinear verbunden; die Methode ist für uns nicht brauchbar.

## 7. 16×8 (Hg, U=8, 54+54, APBC in y)

**Erster Lauf (rückwärts):** Kaltstart im Twist ($A=0{,}075$, 500 Schritte), dann je 200 Schritte mit abklingender Lernrate bei A=0 und bei A.
Ergebnis: $E(0)=-107{,}3410(58)$, $E(0{,}075)=-107{,}2306(59)$, also $\rho_x=0{,}077(6)$ aus $\Delta E$. Der Strom am selben Twist-Zustand
gab aber $\rho_{\rm Strom}=0{,}102(2)$, 4σ mehr.

**A-Scan (vorwärts, mit Strom):** Vom Zustand bei A=0 aus je 200 Schritte mit abklingender Lernrate bei vier Twists, auf jedem Zustand
Energie und Strom mit 65 536 Samples.

| Twist | $E$ | $\langle\partial H/\partial A\rangle$ | $\rho_{\rm Strom}$ |
|---|---|---|---|
| 0 | −107,4326(115) | 0,009(52) | – |
| 0,025 x | −107,4249(117) | 1,302(54) | 0,1017(42) |
| 0,05 x | −107,3669(112) | 2,588(53) | 0,1011(21) |
| 0,075 x | −107,3200(116) | 3,873(52) | 0,1009(14) |
| 0,05 y | −107,3518(112) | 3,410(62) | **0,1332(24)** |

![E gegen A auf 16×8. Punkte: Energien; kurze Striche: Steigung aus dem Strom; gestrichelt: Parabeln $E_0+2N\rho A^2$ mit $\rho$ aus dem Strom,
punktiert: mit $\rho$ aus einem Fit an $\Delta E$.](../plots/EvsA_168.png){width=85%}

- **$\rho_x=0{,}101(1)$, unabhängig von A.** Die Antwort ist rein quadratisch, der Zustand folgt dem adiabatischen Zweig. Eine Umordnung
  (Niveaukreuzung, Abschnitt 8) findet nicht statt.
- **Die 0,077 waren ein Artefakt.** Getrennt trainierte Zustände haben Energieversätze von einigen 0,01; geteilt durch $2NA^2=1{,}44$ wird daraus
  ein Fehler von 0,02 in $\rho$. Der neu trainierte A=0-Zustand liegt sogar 0,09 tiefer als der alte. Innerhalb der Vorwärtslinie passen die
  Energiedifferenzen grob (0,008/0,066/0,113 gegen erwartet 0,016/0,065/0,145, Fehler je 0,016); der Fit an $\Delta E$ gibt 0,082, getragen vom
  Punkt bei 0,075 (2σ).
- **Der Strom ist der robuste Schätzer.** Er wird an jedem Zustand für sich gemessen (Hellmann–Feynman), braucht keinen Partnerzustand und ist
  gegen Trainingsversätze immun. Getestet bei U=0 auf 4×4 gegen den exakten Wert.
- **$\rho_y=0{,}133(2)$**, also $\rho_y/\rho_x=1{,}32$ (frei 1,20). Die Vorhersage aus dem Reduktionsfaktor von $x$ war 0,12, 10 % zu niedrig.

## 8. Schaleneffekte und wie man sie herausrechnet

Auf einem endlichen Gitter gibt es nur diskrete Impulse; welche Zustände an der Fermikante gerade noch besetzt sind, hängt von Größe, Form und
Randbedingungen ab. Die Steifigkeit freier Fermionen, $\rho_0=\frac1{2N}\sum_{\rm besetzt}\partial^2\varepsilon/\partial k_x^2$, zeigt das direkt
(Hg-Parameter, gleiche Füllung und Randbedingungen wie im NQS):

| Gitter | Lücke an der Fermikante | $\rho_0$ x | $\rho_0$ y |
|---|---|---|---|
| 12×6, PBC | 0,47 | 0,306 | 0,232 |
| 16×8, APBC y | 0,25 | 0,249 | 0,299 |
| 8×8, 27+27, PBC | 0,67 | 0,225 | 0,225 |
| unendlich, $n=0{,}86$ | – | 0,257 | 0,257 |

- **Anisotropie:** Auf 12×6 ist $x$ die „starke“ Richtung, auf 16×8 die „schwache“. Der NQS zeigt bei A=0 dieselbe Anisotropie der kinetischen
  Bindungsenergien ($k_y/k_x$ = 0,77 bzw. 1,19; frei 0,70 bzw. 1,28). Sie ist ein Schaleneffekt, kein Streifenanzeichen.
- **Niveaukreuzung:** Auf 16×8 kreuzen bei U=0 zwischen $A=0{,}06$ und $0{,}075$ Niveaus. Ein umgeordneter Zustand hätte einen negativen Strom
  ($\rho_{\rm Strom}=-0{,}158$ bei U=0). Der NQS-Zustand hat einen großen positiven Strom: Er folgt dem adiabatischen Zweig.
- **Reduktionsfaktor:** $f=\rho_{\rm NQS}/\rho_0$ trennt die Wirkung der Korrelationen von der Bandstruktur. Auf 12×6: Hg $f=0{,}49$, t′=0 $f=0{,}40$
  (freie Werte 0,306 bzw. 0,193). Auf 16×8 (Hg): $f_x=0{,}41$, $f_y=0{,}45$. $f$ streut also über Gitter und Richtungen um ±10 %; mit $f\approx0{,}43$
  folgt für das unendliche Gitter $\rho\approx0{,}11$ (Spanne 0,105–0,125). Der Faktor ~2 zwischen Hg und t′=0 auf 12×6 stammt überwiegend aus dem freien Band; im unendlichen Gitter
  bleibt mit dem 16×8-Faktor etwa 1,4 (≈0,11 gegen 0,080 mit $f\rho_0^\infty$).

## 9. Korrelationen im Hg-Zustand auf 16×8

Gemessen an $E(0)$-Zustand mit 4096 Samples:

- **Ladung $N(q)$:** glatt, ohne Peak; bei kleinen $q$ linear in $|q|$. Keine Streifen.
- **Spin $S(q)$:** breites Maximum um $(\pi,\pi)$, entlang $q_x$ flach ($(\pi\pm\pi/4,\pi)$ gegen $(\pi,\pi)$ innerhalb 1σ); AF-Korrelationen sehr kurzreichweitig.
- **d-Wellen-Paarkorrelation $P_d(r)$:** entlang $x$ 0,032 ($r=2$), 0,010 ($r=3$), dann ein Plateau 0,003–0,0045 bis $r=8$; der unkorrelierte
  Anteil (aus $G(r)$) ist dort $\lesssim4\cdot10^{-4}$.

**Vorsicht bei der Deutung.** Die Paarsignale des Ansatzes sind nicht robust:

| Zustand | Paarkorrelation bei großem Abstand |
|---|---|
| t′=0, 12×6 | Plateau ≈ 0,005 – obwohl die Literatur dort keine Supraleitung findet |
| Hg, 12×6 (ohne `--cy`) | ≈ 0 |
| Hg, 16×4 | ≈ 0,006 |
| Hg, 16×8 (mit `--cy`) | Plateau ≈ 0,004 |

Ein Plateau beweist hier also keine Supraleitung; der Verdacht, dass der Paarteil des Ansatzes Paarung begünstigt, bleibt. Die Frage $D$ gegen $\rho_s$
ist damit offen. Die Steifigkeit selbst ist davon nicht betroffen – sie ist die belastbarere Größe.

## 10. Der Faktor c

**s-Welle (selbst bestimmt).** Für das attraktive Hubbard-Modell ist DQMC exakt. Aus $T_{KT}$ (Schnittpunkte mit $2T/\pi$, L = 8–16) und $\rho_s(0)$:
$c=0{,}90\pm0{,}05$ bei $n=1/2$ und $0{,}90\pm0{,}04$ bei $n=7/8$. Das klassische XY-Modell hat 0,893. $c$ ist hier robust gegen die Füllung.

**d-Welle (nicht selbst bestimmbar).** Knotenquasiteilchen bauen $\rho_s(T)$ zusätzlich linear ab: $\rho_s(T)\approx\rho_s(0)-\frac{2\ln2}{\pi}\alpha^2\frac{v_F}{v_\Delta}T$
(Lee–Wen, aus dem Gedächtnis). Zwei Abschätzungen:

| Quelle | Anfangssteigung $b$ von $\rho_s(T)/\rho_s(0)$ pro $T/T_c$ | $c_d\approx0{,}893\,(1-b_{\rm QT})$ |
|---|---|---|
| YBCO-Werte (aus dem Gedächtnis) | 0,5–0,6 | 0,36–0,45 |
| Hg1201, μSR an Pulvern, $\delta=0{,}154$, $T_c\approx95$ K (Panagopoulos et al., Abb. 1b abgelesen) | gesamt ≈ 0,7; davon ~0,2 Phasenfluktuationen | 0,27–0,45 |

**Warum wir $c_d$ nicht selbst berechnen können.** Auf erreichbaren Clustern ist der Niveauabstand an der Fermikante (0,12 t auf 16×8, 0,24 t auf 12×6)
größer als die d-Wellen-Lücke ($\Delta_0\approx0{,}09\,t$) und viel größer als $T_c\approx0{,}018\,t$. Eine Quasiteilchen-Rechnung sähe auf 12×6 eine
Lückenverschiebung von höchstens 0,015 t auf einem Sockel von 0,24 t – kleiner als die Trainingssystematik. Eine Rechnung bei endlicher Temperatur sähe
einen künstlich gegappten Cluster und lieferte systematisch den s-Wellen-Wert. Erst ab etwa 32×32 wird die Lücke sichtbar, für $T_c$ selbst bräuchte
man noch viel mehr.

**Die unbequeme Konsequenz.** $c_d$ ist im Wesentlichen das experimentelle Verhältnis $T_c/J$: Mit $\lambda_{ab}(0)\approx155$ nm (Spanne 148–165 nm; μSR 194/148 nm bei $p\approx0{,}075/0{,}22$, NMR 176 nm bei $T_c=74$ K, auf optimale Dotierung interpoliert)
ist $J\approx250$ K (220–270 K), also $T_c/J\approx0{,}39$ (0,36–0,45). Wer $T_c=c_d\rho t$ mit diesem $c_d$ ausrechnet, vergleicht in Wahrheit nur unser $\rho$ mit dem
experimentellen $J\approx0{,}046\,t$ (0,041–0,051).

## 11. T_c

| | $\rho$ | $c=0{,}9$ (voll gegappt) | $c_d=0{,}45$ | $c_d=0{,}3$ |
|---|---|---|---|---|
| Hg, 12×6 | 0,151 | 730 K | 360 K | 240 K |
| Hg, 16×8, x | 0,101 | 485 K | 245 K | 160 K |
| Hg, 16×8, $\sqrt{\rho_x\rho_y}$ | 0,116 | 560 K | 280 K | 185 K |
| Hg, unendlich ($f\rho_0^\infty$, Schätzung) | ≈ 0,11 | 530 K | 265 K | 175 K |
| t′=0, 12×6 | 0,077 | 370 K | 185 K | 125 K |
| Experiment Hg1201 | $J\approx0{,}046\,t$ | | 97 K | |

Auf dem anisotropen 16×8-Gitter bestimmt im XY-Bild das geometrische Mittel $\sqrt{\rho_x\rho_y}$ die KT-Temperatur.
Die Aussage, die nicht von $c$ abhängt: **$\rho_{\rm Modell}\approx0{,}11$ liegt etwa 2,4× über $J_{\rm exp}$ (2,1–3,0).** Mögliche Gründe, ungefähr nach Gewicht:
endliche Größe (nach der Schalenkorrektur eher ±15 % als ein Faktor 2), $D\neq\rho_s$ (nicht entschieden), Einbandmodell ohne Unordnung, Zwischenlagen und Phononen ($\lambda$ des echten
Materials enthält Unordnung).

## 12. Was die Rechnung für die Suche nach höherem T_c hergibt

- **Steifigkeit ist zugänglich**, der Quasiteilchenbereich ($c_d$) nicht. Für Vergleiche zwischen Parametersätzen genügt das, solange $c_d$ wenig
  variiert – experimentell gilt für Kuprate grob $T_c\propto\rho_s(0)$ (Uemura), $T_c/J\approx0{,}3$–0,5.
- **Zerlegung $\rho=f\cdot\rho_0$:** Die freie Bandstruktur ($\rho_0$) ist trivial berechenbar; nur der Reduktionsfaktor $f$ braucht den NQS.
- **Grenzen:** Im überdotierten Bereich begrenzt die Paarung $T_c$, nicht die Phase ($T_c\approx\min(c\rho_s,T_{\rm Paar})$); die Paarstärke ist bei uns
  nur unsicher messbar (Abschnitt 9).
- **Knotenfreie Paarung** würde $c$ von ~0,4 auf ~0,9 heben, also einen Faktor 2–3 in $T_c$ bei gleicher Steifigkeit. Im Einband-Modell mit
  d-Welle sind die Knoten symmetrisch erzwungen. In Bilayer-Hubbard-Modellen finden DCA-Rechnungen bei stärkerer Lagenkopplung knotenfreie
  s±-Paarung mit höherem $T_c$ (Maier & Scalapino 2011). Dort wäre auch $c$ für uns berechenbar, weil die Lücke groß gegen den Niveauabstand ist.

## Quellen

[1] M. Hirayama, Y. Yamaji, T. Misawa, M. Imada, „Ab initio effective Hamiltonians for cuprate superconductors“, Phys. Rev. B 98, 134501 (2018) – Tabelle III.

[2] M. Xu, L. H. Chung, M. Qin, U. Schollwöck, S. R. White, S. Zhang, „Coexistence of superconductivity with partially filled stripes in the Hubbard model“,
Science 384 (2024), arXiv:2303.08376.

[3] C. Panagopoulos et al., „Effects of carrier concentration on the superfluid density of high-Tc cuprates“, arXiv:cond-mat/9903117 – Abb. 1(b).

[4] T. A. Maier, D. J. Scalapino, „Pair structure and the pairing interaction in a bilayer Hubbard model“, arXiv:1107.0401.

[5] P. A. Lee, X.-G. Wen, Phys. Rev. Lett. 78, 4111 (1997) (aus dem Gedächtnis zitiert).

[6] Y. J. Uemura et al., Phys. Rev. Lett. 62, 2317 (1989) (aus dem Gedächtnis zitiert).

Daten: `data/nqs/rh168/` (16×8: `final/`, Korrelationen `cr168_A0c.out`, Strom `cj168_*.out`), `data/nqs/hist/`, `data/nqs/phaseresp/`;
Code `code/nqs_sbp.py` (Optionen `--current`, `--eloc`, `--pair`, `--resume`).
