# Gutachten: Die Kette „Struktur → $T_c$“ für Hg1201

Unabhängiges Gutachten zum Projekt „$T_c$ von HgBa$_2$CuO$_{4+\delta}$ aus ab initio Parametern, NQS-Steifigkeit und DQMC-Eichung“.
Fassung vom 14.12.2026 (Nacht; Nachträge zur Slater-Gegenprobe mit Uhrzeit gekennzeichnet). Grundlage: alle Notizen in `notes/` (v. a. `projekt_hg1201.md` bis zum Eintrag vom 14.12., 06:00),
`weg_hg1201_tc.md`, `entscheidungen.md`, `offene_fragen.md`, `ansatz_grenzen.md`, `laeufe_index.md`, `code/nqs_sbp.py`, `code/pd_wick.py`,
`hg1201/README.md`, die Daten der Slater-Gegenprobe unter `data/nqs/slater/v/` sowie die unten zitierte Literatur.

**Kennzeichnung der Aussagen**

- **[P]** Ergebnis des Projekts (aus den Notizen/Daten übernommen, nicht neu gerechnet).
- **[R]** von mir für dieses Gutachten nachgerechnet (Skripte unter `notes/abb/review/calc/`: Schalenlücken, freie Steifigkeiten, V-Scores,
  Umrechnung der Paaramplituden, Optik; `cur44_run.sh` für den 4×4-Stromtest).
- **[L]** Literatur, Volltext oder Abstract von mir in dieser Nacht gelesen (Stelle angegeben, wo es auf die Zahl ankommt).
- **[G]** aus dem Gedächtnis, nicht nachgeprüft.
- **[U]** mein Urteil oder meine Spekulation.

---

## 1. Kurzfazit

**Gesamturteil [U].** Die Kette $T_c = c\,\rho_s(0)\,t$ ist ein vernünftiger, sehr gut dokumentierter Ordnungsrahmen, und viele Einzelschritte sind
handwerklich sauber: DFT/Wannier, die DQMC-Eichung von $c$ im attraktiven Modell, der Strom-Schätzer für $\rho$, die ED-Tests. Als *Vorhersage*
von $T_c$ trägt sie in der jetzigen Form aber nicht. Die Zahl 175 K (Spanne 145–260 K) ist keine Schätzung mit kontrolliertem Fehlerband, sondern
im Wesentlichen eine **obere Abschätzung** (alle großen Korrekturen, die sich benennen lassen, wirken nach unten), die fast ganz an $\rho_s(0)$ hängt – und $\rho_s(0)$ hängt an einer Frage, die das Projekt mit seinen Mitteln nicht
entscheiden kann: ob der Modellgrundzustand ein nahezu homogener d-Wellen-Supraleiter ist oder ein Streifenzustand mit schwacher oder ohne
Supraleitung. Gruppen mit um Größenordnungen mehr Rechenzeit (Rende et al.: 7000 H200-GPU-Stunden; Chen et al.: bis 1024 GPUs) finden
dafür eine Konkurrenz auf der Skala von **wenigen milli-$t$ pro Platz** [L].

**Kernbefunde**

1. **$c$ ist nicht der Engpass, $\rho$ ist es.** Experimentell $T_c/J\approx0{,}39$ für Hg1201; das effektive Modell des Projekts gibt mit gemessenem
   $J$ $c_d=0{,}44$–0,49 [P]. Der Faktor 1,8 zur Messung steckt in $\rho$ (NQS 0,11 $t$ gegen $J_{\rm exp}\approx0{,}046\,t$), wie das Projekt selbst
   festgestellt hat. Die In-plane-Optik von Hg1201 (van Heumen et al. 2007) zerlegt diesen Faktor 2,4 grob [R]: Schon das Drude-Gewicht des Normalzustands ist im
   Material ~1,7-mal kleiner als das $D$ des NQS-Zustands, und im Material kondensieren davon ~60 % (4.6). Der NQS-Zustand ist also zu kohärent, nicht
   nur „nicht suprafluid genug“.

2. **Die Kette trennt nicht zwischen Supraleiter und Metall/Streifen.** Für $t'=0$, wo nach Konsens keine Supraleitung vorliegt, ergibt dieselbe Kette
   $\rho^\infty\approx0{,}08$ [P] und damit ein „$T_c$“ von 130–210 K (3.2, Punkt 6). Und $\rho$ hängt offenbar nicht an der Paarung: Die 12×6-Hg-Linie
   *ohne* Paarplateau hat das größte $f=\rho/\rho_0=0{,}49$, Linien *mit* Plateau 0,40–0,45 [P/R, Vorbehalt in 2.2]. Gemessen wird das Drude-Gewicht
   der kurzreichweitigen Korrelationen; ob es suprafluid ist, bleibt offen.

3. **Das ODLRO-Plateau ist ein Endlichkeitswert des Paarprodukt-Zweigs.** $P_d\approx0{,}0055$ entspricht einer Paaramplitude pro Bindung
   $\Delta_b\approx0{,}037$ [R] – genau dem 12×12-Wert des Original-SBP ($\approx0{,}036$), das im Limes 0,022(1) gibt; CP-AFQMC findet 0,017(3),
   mVMC für das ab initio Hg1201-Modell ≈0,022 [L]. Paarprodukt-Backflow zeigt dasselbe Plateau auch bei $t'=0$, wo die tiefsten bekannten Zustände
   nicht supraleitende Streifen sind (Chen et al. 2026) [L]; im Projekt sind die 12×6-Vertices für $t'=0$ und $t'=-0{,}2$ gleich [P], und auf 10×10 hat ein
   SBP-Zustand, der energetisch 0,53 *über* einem plateaufreien Slater-Zustand liegt, trotzdem ein klares Plateau (b1010, ~0,004) [P, 14.12.]. Das
   Abbruchkriterium D vom 27.11. ist damit formal nicht erfüllt.

4. **Die Variationsgenauigkeit reicht für die Entscheidung nicht.** Varianz pro Platz 0,06–0,10 [P] gegen 0,035 (Original-SBP, 12×12) und
   0,013–0,02 (beste neuronale Tensornetze) [L]; daraus grob 0,01 $t$ pro Platz Energiefehler [R], das 5- bis 10-Fache der Konkurrenzskala.
   Ein Energievergleich SBP gegen Slater entscheidet daher nichts (Viteritti et al. 2026: fast gleiche Energien, qualitativ verschiedene Korrelationen).
   Die Gegenprobe der Nacht passt dazu: Der Slater-Zustand hat auf 10×10 und 12×12 kein Plateau; konvergiert liegt er auf 10×10 3–6 milli-$t$ pro
   Platz über SBP (bei *kleinerer* Varianz als der einzeln trainierte SBP-Zustand), auf 12×12 ~11 milli-$t$ (Slater dort nicht konvergiert). Abstände
   dieser Größe sind 10- bis 50-mal die plausible Kondensationsenergie und messen die Ausdruckskraft der Ansätze (kurzreichweitige Singuletts), nicht
   ODLRO. Die Schlussfolgerung im Logbuch („die Kette steht auf diesem Glied“) halte ich deshalb für zu stark (3.3, 3.4).

5. **Die Modellebene ist unsicherer, als das Fehlerbudget sagt.** Je nach ab initio Verfahren $t=0{,}461$–0,544 eV, $U/t\approx7{,}4$–9,5,
   $t''/t=+0{,}08$–0,18 [L/P]; die beiden neueren Modelle haben $U/t<8$, dafür große Nachbarwechselwirkungen $V_1\approx0{,}8$–1,0 eV, die im
   Projektmodell fehlen. Nach Ohgoe et al. (2020) senken die $V_n$ die langreichweitige Paarkorrelation um fast eine Größenordnung, stabilisieren aber
   den homogenen Supraleiter gegen Streifen [L]. $t''$ hat im Projekt selbst den größten beobachteten Einfluss auf die Paarung [P].

**Die drei wichtigsten Empfehlungen** (Details und Kosten in Abschnitt 5)

1. **Neu einordnen.** $\rho$ als „Drude-Gewicht des translationsinvarianten Paarprodukt-Zweigs auf endlichen Clustern“ berichten und das Ergebnis
   ehrlich als **„$T_c$ des homogenen d-Wellen-Zweigs“** bezeichnen – das $T_c$, das das Modell hätte, wenn es homogen supraleitend wäre (das im Projekt
   am 30.11. notierte „abgeschwächte Ziel“). Das ist eine wohldefinierte obere Abschätzung, Band $c_d\in[0{,}3;0{,}5]$; die Negativkontrolle $t'=0$
   offen nennen. Wo möglich auf **Verhältnisse und Trends** umstellen
   ($t''$, $U/t$, $V_n$, Dotierung), bei denen sich $c$ und ein Teil des Ansatz-Bias herauskürzen.
2. **Die Slater-Gegenprobe zu einem echten Test ausbauen:** einen mindestens gleich ausdrucksstarken Gegenansatz verwenden (frei gelernte
   Backflow-Orbitale oder Pfaffian), beide bis zur Sättigung trainieren und $E$, $P_d(r_{\max})$ **und $\rho$ (Strom)** entlang einer Folge
   zunehmender Genauigkeit gegen die Varianz auftragen; dazu Paar-Strukturfaktor $S_d(q)$ statt Plateau-Mittelwert. Plus ein
   **Eichpunkt** gegen veröffentlichte Zahlen: 12×12 PBC, $t'=-0{,}2$, $t''=0$, 63+63 (geschlossene Schale [R]) gegen Rende et al. (2026), Tab. I/Abb. 4.
3. **Modellempfindlichkeit von $\rho$ messen** (gleiche Clustergröße): $t''=0{,}08$ gegen 0,18; ab initio Satz mit $V_n$ gegen $U=8$ ohne $V_n$;
   $U/t$ 6/10. Erst damit bekommt das Fehlerbudget eine Grundlage.

**Streichen oder ruhen lassen [U]:** Quasiteilchen-Lückenfits, lokaler Ansatz/Gewichtsübertragung als Physikwerkzeug, Byers–Yang, Tangentialmethode,
Josephson-DMRG auf Breite 4, weitere 4×4/6×3-ED-Vergleiche, weitere Verfeinerung von $c_d$.

---

## 2. Bewertung der Kette

### 2.1 Struktur → Bandstruktur → $t, t', t''$

**Was gemacht wurde [P].** QE/PBE an der Neutronenstruktur (Chmaissem 1993), Wannier90 für das Cu-$d_{x^2-y^2}$-artige antibindende Band,
Fensterscan, Orbitalprojektion zur Zweigwahl, Zweibandkontrolle mit $d_{z^2}$ (Sakakibara-Mechanismus für La$_2$CuO$_4$ reproduziert).
Ergebnis $t=0{,}461$ eV, $t'/t=-0{,}19$, $t''/t=+0{,}18$, stabil über die vernünftigen Fenster.

**Urteil [U].** Dieser Teil ist solide und gut dokumentiert. Die eigentliche Unsicherheit liegt nicht in der Wannier-Konstruktion, sondern in
der Korrektur jenseits von DFT und in der Wahl des Orbitals. Die Literatur zeigt die Spanne:

| Quelle | Verfahren | $t$ (eV) | $t'/t$ | $t''/t$ | $U$ (eV) | $U/t$ | $V_1$ (eV) |
|---|---|---|---|---|---|---|---|
| Projekt [P] | PBE + Wannier (1 Band) | 0,461 | −0,19 | +0,18 | (cGW übernommen) | 8 (gewählt) | – |
| Hirayama et al. 2018, Tab. III [P, dort selbst gelesen] | GWA | 0,453 | −0,16 | +0,11 | 4,37 | 9,6 | – |
| dto. | cGW-SIC | 0,461 | −0,26 | +0,16 | 4,37 | 9,5 | – |
| Ohgoe et al. 2020, Tab. I (Hirayama et al. 2019) [L] | MACE, 1 Band | 0,509 | −0,25 | +0,15 | 3,85 | **7,56** | 0,83 ($V_2$ 0,46, $V_3$ 0,32, $V_4$ 0,27) |
| Morée et al. 2022 / Schmid et al. 2023, Tab. I [L] | MACE, AB-Orbital | 0,544 | −0,20 | +0,08 | 4,00 | **7,35** | **1,00** ($V_2$ 0,60, $V_3$ 0,45) |

Auffällig [U]:

- **$U/t=8$ ist nicht „gerundetes cGW“.** $U(0)=4{,}37$ eV (Hirayama 2018) mit dem Projekt-$t=0{,}461$ eV ergibt 9,5; die im Projekt genannten 8,6
  sind $4{,}37/0{,}509$, mischen also das $U$ von 2018 mit dem $t$ der späteren Rechnung, deren eigenes $U$ 3,85 eV ist ($U/t_1=7{,}56$). Das ist eine
  kleine Inkonsistenz in der Herleitung; sie zeigt vor allem, dass $U/t$ zwischen ~7,4 und ~9,5 offen ist und dass die beiden neueren ab initio
  Modelle *unter* 8 liegen – dafür aber mit großen $V_n$.
- **Die Nachbar-Coulombterme sind groß** ($V_1/t\approx1{,}8$ im MACE-Modell). Ein reines Hubbard-Modell mit dem lokalen ab initio $U$
  überschätzt die effektive lokale Korrelation, wenn man $V_n$ weglässt; Schüler et al. (2013) zeigen allgemein, dass das optimale effektive
  $U^*$ um einen gewichteten Mittelwert der $V_n$ kleiner ist [L, Abstract]. Für Kuprate habe ich keine quantitative Zahl geprüft [U].
- **$t''/t$ variiert um einen Faktor 2** (0,08–0,18). Im Projekt hat gerade $t''$ den stärksten beobachteten Einfluss auf die Paarung (12×6: Plateau
  bei Xu-Parametern $t''=0$, keines bei Hg-Parametern) [P].
- $T_c\propto t$: allein die Spanne 0,461–0,544 eV sind ±8 % um den Mittelwert.

**Einband gegen Mehrband.** Materialtrends von $T_c^{\max}$ korrelieren in der Literatur mit der Ladungstransferenergie bzw. dem Sauerstoff-Lochgehalt
(Weber et al. 2012; Kowalski et al. 2021; Rybicki et al. 2016) [G für die Details]. Ein Einbandmodell kodiert das nur indirekt über $t'$, $U$, $V_n$.
Wang et al. (arXiv:1310.0148) finden außerdem, dass Hg1201 unter Verspannung mit LSCO-gleichen CuO$_6$-Oktaedern trotzdem ein viel höheres $T_c$ behält,
und schließen „CuO$_2$ plane alone is not enough“ [L, Abstract]. Für die Hg1201-Zahl allein ist das kein Einwand; für den geplanten Materialvergleich
(Hg gegen La) ist es einer.

### 2.2 Modell → $\rho_s(0)$ (NQS)

**Was gut ist [P/U].**

- Der Schätzer: Hellmann–Feynman-Strom $\rho=\langle\partial H/\partial A\rangle/(4NA)$ statt Energiedifferenzen getrennt trainierter Zustände. Das beseitigt
  den dominanten Trainingsversatz (16×8: 0,077 → 0,101; A-Scan konstant auf 1 %). Bei $U=0$ exakt geprüft, bei $U=8$ auf 4×4 +4–5 % gegen ED
  (meine Probe, Punkt 6 unten).
- Die Normierung: $J=\hbar^2d/(4\mu_0e^2\lambda^2)$ ist dieselbe Größe wie das $\rho$ der Kette; ich habe $J(\lambda=155\,{\rm nm}, d=0{,}951\,{\rm nm})=247$ K
  $=0{,}046\,t$ nachgerechnet [R].
- Die freie Referenz: $\rho_0^\infty(n=0{,}86)=0{,}257$, $\rho_0(16\times8)=0{,}249$, $\rho_0(12\times6)=0{,}307$ nachgerechnet [R].
- Die Validierung im attraktiven Modell (8×8 gegen DQMC, 1–4 %) und auf 4×4 $U=8$ 5+5 (+5–7 %), der Mott-Test (Relaxation >100 %).

**Wo die Unsicherheit liegt [U].**

1. **$D$ gegen $D_s$.** Die Twist-Krümmung misst bei $T=0$ das Drude-Gewicht; nur im Supraleiter ist $D=D_s$ (Scalapino, White, Zhang 1993 [G]).
   Das Projekt sagt das selbst. Solange die Supraleitung nicht gezeigt ist, ist $\rho$ eine obere Schranke von $\rho_s$ – und zwar eine
   Schranke für den *Variationszustand*, nicht für den wahren Grundzustand.
   Die Projektdaten deuten zudem darauf hin, dass $\rho$ von der Paarung entkoppelt ist: $f=\rho/\rho_0$ ist 0,49 für den 12×6-Hg-Zustand *ohne* Plateau,
   0,40–0,42 für 12×6 $t'=0$ und 0,41/0,45 für 16×8 Hg, beide *mit* Plateau [P; $\rho_0$ für 12×6 $t'=0$: 0,193 (x) [R]]. Vorbehalt: $P_d$ ist auf 12×6
   nur an h126_s1/q126_s1 gemessen, $\rho$ an deren Fortsetzungen (th126_*_cy2, fq126_*); auf 16×8 $P_d$ an rh168_A0c, $\rho$ an fh168_*. Eine
   $P_d$-Messung an th126_A0c_cy2 (12×6, eine Stunde) würde das klären. Gilt der Befund, liefert die Twist-Messung im Wesentlichen das Drude-Gewicht der
   kurzreichweitigen Korrelationen; ob es suprafluid ist, entscheidet sie nicht.
2. **Zweigwahl des Ansatzes.** Der translationsinvariante Paarprodukt-Ansatz mit d-Saat landet verlässlich im „homogenen d-Wellen-Zweig“ (genau dafür
   wurde SBP konstruiert, Rende et al. 2026). Liegt der wahre Grundzustand im Streifenzweig, ist dessen $D$ vermutlich deutlich kleiner (Streifen
   sind zumindest bei $t'=0$ ladungsisolierend oder schwach metallisch). Der Effekt auf $\rho$ ist **einseitig nach unten** und kann ein Faktor 2
   oder mehr sein [U]. Hinweis aus dem Projekt selbst: Der lokale Ansatz ohne Fernkorrelationen gibt +10 % mehr $\rho$ [P] – die Richtung stimmt,
   die Größe ist ein unterer Schätzwert des Effekts.
3. **Endliche Größe und Schalen.** Die Korrektur $\rho^\infty=f\,\rho_0^\infty$ mit $f$ aus nur zwei Clustern verschiedener Form und Randbedingung
   (12×6 PBC: $f=0{,}49$; 16×8 APBC-y: 0,41/0,45) ist plausibel, aber nur teilweise geprüft. Auf 12×6 ändert der Rand $\rho$ um 17 % (APBC-x 30+30:
   0,1212 gegen PBC 31+31: 0,1461, Strom bei $A=0{,}05$) [P]; nach Division durch $\rho_0$ (0,240 bzw. 0,307 [R]) bleiben 6 % ($f=0{,}51$ gegen 0,48) –
   die Schalenkorrektur fängt den Großteil des Randeffekts ab [R]. Die Größenordnung ±20 % für den Limes halte ich für ehrlich, eine Konvergenz von $f$
   mit der Größe ist nicht gezeigt.
4. **Konvergenz.** 16×8 mit 500+200 Iterationen, $d=32$, 4 Schichten; das Original verwendet $d=72$, 8 Schichten, $P\approx5\cdot10^5$, 12 288 Samples
   und ~$10^4$ Schritte (Rende et al. 2026, Methods) [L]. Wie stark $\rho$ von der Varianz abhängt, ist nicht gemessen. Bei Paarungs-Observablen weiß man
   aus Viteritti et al. (2026), dass sie sich mit der Varianz systematisch verschieben.
5. **Sauberes Modell gegen reales Material.** Selbst ein exaktes $D_s$ des sauberen Modells muss nicht gleich dem gemessenen $J$ sein. Homes' Gesetz
   ($\rho_s\propto\sigma_{dc}T_c$; Homes et al. 2004 [G]) und die sehr kleinen $\rho_{s0}$ überdotierter LSCO-Filme (Božović et al. 2016 [L, nur
   Zusammenfassung]) zeigen, dass in realen Kupraten nur ein Teil des Drude-Gewichts kondensiert. Für Hg1201 selbst kondensieren nach der Optik
   ~60 % des normalen Drude-Gewichts (Abschnitt 4.6); ein Faktor ~1,5 zwischen dem $D$ eines exakt gelösten sauberen Modells und $J_{\rm exp}$ wäre
   also nicht überraschend [U]. Der Vergleich „NQS-$\rho$ gegen $J_{\rm exp}$“ vermischt also Ansatzfehler, Modellfehler und Materialeffekte.
6. **Der Strom-Schätzer ist rauscharm, aber nicht fehlerfrei [U].** Hellmann–Feynman gilt für den *optimalen* Zustand der Ansatzklasse:
   $dE^*/dA=\langle\partial H/\partial A\rangle$ nur bei $\partial E/\partial\theta=0$. Ist der Twistzustand unvollständig relaxiert
   ($\theta=\theta^*(A)+\delta\theta$), ist der Strom in **erster** Ordnung in $\delta\theta$ verfälscht, die Energie nur in zweiter. Für einen von $A=0$
   aus nachtrainierten Zustand zeigt $\delta\theta$ zum ungetwisteten Zustand hin, dessen Strom der diamagnetischen Schranke entspricht – der Fehler
   geht also **nach oben**. Die Konstanz über $A$ (0,1017/0,1011/0,1009) schließt das nicht aus, wenn der relaxierte Anteil $A$-unabhängig ist. Im
   Projekt ist der Stromoperator nur bei $U=0$ geprüft (exakt darstellbarer Zustand); gegen ED bei $U=8$ mit trainierten Zuständen nicht. Hinweis
   in den Daten: Auf 16×8 liegt $\rho$ aus Energiedifferenzen in derselben Vorwärtslinie bei 0,082(~0,010), aus dem Strom bei 0,101 – das Projekt deutet das
   als Trainingsversatz der Energie, eine Überschätzung durch den Strom ist mindestens ebenso gut verträglich. Der Kaltstart im Twist (rh168_x0.075c, ohne
   Lag zum $A=0$-Zustand) gibt ebenfalls 0,102 – das spricht gegen einen großen Effekt.

   **Eigene Probe (14.12.) [R]:** `--current` an den vorhandenen 4×4-5+5-Zuständen ($U=8$, $t'=0$, 65 536 Samples, CPU):

   | Zustand | $\rho$ aus Strom | $\rho$ aus $\Delta E$ gegen A0c [P] | ED (Steigung / Sekante) |
   |---|---|---|---|
   | p44n5_A0.1 | 0,1397(14) | 0,143(7) | 0,1342 / 0,1348 |
   | p44n5_A0.2 | 0,1367(8) | 0,142(2) | 0,1302 / 0,1329 |
   | p44n5_A0.2_cy | 0,1359(8) | 0,139(2) | 0,1302 / 0,1329 |

   (ED-Steigung aus $E(A)=E_0+aA^2+bA^4$ durch die drei ED-Punkte; Kontrolle p44n5_A0c: $J=0{,}000(9)$.) Der Strom liegt 4–5 % über ED, die Energiedifferenz 5–7 %: kein großer Fehler
   erster Ordnung, auf 4×4. Nur bedingt übertragbar, weil die 4×4-Zustände fast exakt sind (Fidelity 0,999), die 16×8-Zustände nicht. Weitere Prüfung
   (Strom entlang des Twist-Trainings auf 16×8) siehe Abschnitt 5 (Punkt 7).

### 2.3 Der Faktor $c$

- **s-Welle [P].** Die DQMC-Eichung im attraktiven Modell ist das handwerklich stärkste Element des Projekts: $c=0{,}90\pm0{,}04$ bei $n=7/8$ und
  $0{,}90\pm0{,}05$ bei $n=1/2$, XY-Wert 0,893. Saubere KT-Analyse mit $\ln^2 L$-Korrektur. Literatur (Paiva 2004, Fontenele 2022, He 2026) reproduziert.
- **d-Welle [P].** $c_d=0{,}30$ aus zwei unabhängigen effektiven Rechnungen (KT-RG und Blockphasen-MC). Mit gemessenem $J$ statt NQS-$\rho$ aber
  $c_d=0{,}44$–0,49 – das zeigt, dass $c_d$ über $\Delta_0/t_{\rm eff}$ an $\rho$ gekoppelt ist und Fehler in $\rho$ teilweise kompensiert.
- **Urteil [U].** $c$ ist nicht der Engpass. Das empirische Band $T_c/J\approx0{,}39$ (Hg1201) bzw. grob 0,3–0,6 für optimal dotierte Kuprate (eigene Überschlagsrechnung mit
  $\lambda$-Werten für YBCO und LSCO aus dem Gedächtnis; vgl. Uemura 1989; Emery–Kivelson 1995 [G]) ist für die Kette brauchbarer als jede weitere Verfeinerung des effektiven Modells. Ich würde $c_d\in[0{,}3;0{,}5]$ als Band
  angeben und die Arbeit in $\rho$ stecken.
- **Kopplung zwischen den Lagen.** Hg1201 ist stark anisotrop, $\gamma\approx27$–32 nahe optimal (Eley et al. 2020: 32 aus Magnetisierung; Drehmoment-Messungen,
  u. a. Hofer et al. 2000: 27–30) [L]. Für geschichtete XY-Systeme liegt $T_c$ um einen Betrag $\propto T_{KT}/\ln^2(J/J_\perp)$ über $T_{KT}$ (Hikami–Tsuneto 1980 [G]);
  mit $J/J_\perp\sim\gamma^2\sim10^3$ sind das einige Prozent, höchstens ~10 % [U]. Vernachlässigbar gegen die anderen Fehler, aber mit Vorzeichen
  *nach oben*.
- **Phasen- oder lückenbegrenzt?** Mit $J_{\rm exp}\approx250$ K ist die KT-Phasenskala $(\pi/2)J\approx390$ K, die Paarskala $2\Delta_0\approx9\,k_BT_c$;
  beide liegen weit über $T_c$. Hg1201 ist also im Zwischenbereich, in dem Knotenquasiteilchen $\rho_s(T)$ abbauen und erst dann die Phase
  fluktuiert. Genau das modelliert das effektive Modell des Projekts; der Ansatz ist richtig gewählt [U].

### 2.4 Fehlerbudget, neu bewertet [U]

| Quelle | Wirkung auf $T_c$ | Richtung | Stand der Kontrolle |
|---|---|---|---|
| $t$ (Verfahren) | ±8 % | beide | Literaturspanne |
| $U/t$, fehlende $V_n$ | unbekannt; Faktor ~1,5 auf $\rho$ über $U/t$ = 6–10 (Schätzung im Projektplan) | beide | nicht gerechnet |
| $t''/t$ (0,08–0,18) | unbekannt; auf 12×6 schaltet es die Paarung | beide | nicht gerechnet |
| Ansatz-Zweig (homogen gepaart statt Streifen) | Faktor 1–2,5 | **nur nach unten** | nicht gerechnet |
| $D$ statt $D_s$ | Faktor 1 … ∞ | **nur nach unten** | offen |
| endliche Größe / Schalen | ±20 % | beide | zwei Cluster |
| Konvergenz (Varianz) | ±10–20 % (geschätzt) | eher nach unten | nicht gemessen |
| Strom-Schätzer (unvollständige Relaxation) | −5 % (4×4 gegen ED) bis −20 % (16×8: $\Delta E$ 0,082 gegen Strom 0,101) | nach unten | 4×4 geprüft [R] |
| $c_d$ | 0,3–0,5 | beide | gut eingegrenzt |
| Lagenkopplung | +0–10 % | nach oben | Abschätzung |
| sauberes Modell gegen Material (für den Vergleich mit $J_{\rm exp}$) | Faktor ~1,5 | Modell größer | Optik Hg1201 (4.6), grob |

**Folgerung [U].** Die zentrale Zahl ist besser als „$T_c^{\rm Modell}\lesssim$ 150–260 K, mit unbekanntem einseitigem Abschlag“ formuliert. Die
Übereinstimmung „innerhalb des erwarteten Faktors 2“ ist kein Erfolgskriterium, solange die größten Fehlerposten nur in eine Richtung wirken
und nicht beziffert sind.

---

## 3. ODLRO und Ansatz-Bias

### 3.1 Was die Daten zeigen [P]

$P_d(r)$ flacht ab $r\approx4$ ab: 12×12 ≈ 10×15 ≈ 0,0055, isotrop; 16×8 ($n=0{,}844$) 0,003–0,0045; 10×10 0,008–0,009; 10×5 0,002 (nur $r\le5$);
12×6 Hg ≈ 0 ($V(6,3)=0{,}0005$), 12×6 $t'=0$ und $t'=-0{,}2$ je ≈ 0,005. Der unkorrelierte Anteil aus $G(r)$ ist bei $r\ge4$ klein ($\le5\cdot10^{-4}$).

### 3.2 Warum das Plateau allein nichts entscheidet

1. **Interner Gegenbefund [P].** 12×6: gleicher Vertex bei $t'=0$ (laut DMRG/AFQMC/NQS-Literatur keine Supraleitung bei $U=8$, $\delta\approx1/8$) und
   bei $t'=-0{,}2$ (Supraleitung laut Xu et al.). Das Abbruchkriterium D vom 27.11. („bei $t'=0$ kein $P_d$ über freiem Gas, sonst NQS für $t'\neq0$
   nicht vertrauenswürdig“) ist damit formal **nicht erfüllt**; die Entscheidung vom 1.12., beim Ansatz zu bleiben, hat dieses Kriterium stillschweigend
   außer Kraft gesetzt. Das sollte im Text offen stehen.
2. **Externer Befund [L].** Chen, Chi, Gray, Du, Chan (arXiv:2610.30321): Bei $t'=0$, $U=8$, $\delta=1/8$ sind die tiefsten Zustände (NN-GPEPS, NN-fPEPS)
   nicht supraleitende gefüllte Streifen; BCS- und Pfaffian-Backflow-Zustände zeigen dagegen ein Plateau $C_p\approx1{,}3\cdot10^{-3}$ auf 16×16 und
   extrapolieren zu $\Delta_{SC}=0{,}038$ – ein „nahezu homogener d-Wellen-Supraleiter“ wenige milli-$t$ über dem Streifen. Das ist quantitativ
   genau das Plateau des Projekts ($C_p$-Äquivalent 0,0014 [R]).
3. **Endlichkeit [L/R].** Im Original-SBP (Rende et al. 2026, Abb. 4) fällt $\Delta_{SC}$ von ≈0,036 (12×12) über ≈0,032 (16×16), ≈0,030 (20×20),
   ≈0,029 (24×24) auf 0,022(1) im Limes (Werte aus der Abbildung abgelesen, ±0,001). Das Projekt-Plateau auf 12×12 ($\Delta_b=0{,}037$) entspricht
   dem 12×12-Wert des Originals. Ein Plateau auf $L\le15$ ist also kein Limeswert; der zu erwartende Abschlag ist ~40 % in $\Delta$.
4. **Streuung [P].** Die Werte streuen zwischen ähnlich dichten Clustern um mehr als einen Faktor 2, und 12×6 Hg zeigt gar keins. Eine monotone
   Abhängigkeit von der freien Schalenlücke sehe ich nicht (Lücken [R]: 10×10 0,10; 16×8 0,25; 12×12 0,34; 10×15 0,39; 12×6 0,47; 10×5 1,29).
   Die Übereinstimmung 12×12 ≈ 10×15 bei fast gleicher Platzzahl (144/150) ist kein Größenskalierungstest.
5. **Faustregel [L].** Chen et al. schätzen, dass ein endliches Gitter die Paarung erst auflöst, wenn $N\gtrsim8t/\Delta$; mit $\Delta\sim0{,}02$–0,04
   heißt das $N\gtrsim200$–400. Die Projektcluster (100–150 Plätze) liegen darunter.

6. **Negativkontrolle der ganzen Kette [P/U].** Für $t'=0$, wo nach heutigem Konsens kein Supraleiter vorliegt, liefert dieselbe Kette
   $\rho^\infty\approx0{,}08$ [P, `weg_hg1201_tc.md` Abschnitt 5] und damit mit $c_d=0{,}3$–0,5 ein „$T_c$“ von 130–210 K (mit $c=0{,}9$ sogar ~380 K).
   Eine Kette, die einem nach Konsens nicht supraleitenden Modell ein $T_c$ dieser Größe zuweist, hat in ihrer jetzigen Form keine Trennschärfe für
   die Frage, ob das Modell supraleitet. Das ist der deutlichste Einzelbefund dieses Gutachtens und sollte im Gesamttext stehen.

**Urteil [U].** Das Plateau ist reproduzierbar und methodisch korrekt gemessen, aber es ist eine Eigenschaft des Paarprodukt-Zweigs auf endlichen
Clustern. Für die Frage „SC ja/nein im Modell“ trägt es nichts bei, was nicht schon aus der Konstruktion des Ansatzes folgt.

### 3.3 Die Slater-Gegenprobe: Bewertung des Designs

**Was gut ist.** Gleicher Transformer, ähnliche Parameterzahl (38 946 gegen 39 849 auf 10×10 [P]), gleiche Optimierung und Auswertung, Start vom
freien Fermisee ohne Paarung. Der Slater-Ansatz $\Phi_{im}=e^{ik_m r_i}(1+\sum_a y_{ia}B_{ma})$ mit translationsäquivarianten Merkmalen ist – anders
als die „Determinanten-Backflow“-Ansätze in Gu et al. (2025) und Viteritti et al. (2026) – **translationskovariant** (fester Gesamtimpuls), also im
selben Symmetrierahmen wie SBP. Das ist ein Vorteil: Er vergleicht Paarung gegen Nicht-Paarung, nicht Symmetrie gegen Symmetriebrechung.

**Was der Test nicht leisten kann [U, gestützt auf L].**

1. **Energie allein entscheidet nicht.** Viteritti et al. (arXiv:2604.21978) vergleichen auf 8×8 ($t'=-0{,}2$, $U=8$, $\delta=1/8$) Transformer-Backflow
   mit Slater-Determinante, deren Teilchen-Loch-Variante und Pfaffian. Ohne Symmetrieprojektion liegen die Energien innerhalb von ~2 milli-$t$
   (−0,7451/−0,7465/−0,7471), aber der Slater-Zustand hat $C_p$ bei $|r|\gtrsim3$ um eine Größenordnung kleiner. Erst nach Symmetrieprojektion und
   Varianzreduktion laufen alle auf dasselbe Bild zusammen (Slater-Paarung steigt, Pfaffian-Paarung sinkt leicht). Folgerung: **Kein Plateau im Slater-Zustand
   wäre kein Beleg gegen Supraleitung, und ein Energievorsprung von SBP um einige milli-$t$ kein Beleg dafür.**
2. **Auflösung.** Die bisher gemessenen Unterschiede (4×4: 0,006; 6×3: 0,018; 10×10 nach Konvergenz des Slater-Zustands: 0,32–0,61 gesamt, also 3–6
   milli-$t$ pro Platz) liegen in derselben Größe wie reine Protokolleffekte im Projekt (Joint gegen Einzeltraining auf 10×10: 0,29 = 2,9 milli-$t$ pro Platz;
   Abklingphase auf 12×6: 0,12–0,18) [P]. Mit Varianzen pro Platz von 0,06–0,10 und nicht konvergierten Läufen (SBP fällt bei 300 Iterationen
   noch um ~0,15–0,2 pro 25 Iterationen, siehe Punkt 3) ist ein Energievergleich auf milli-$t$-Niveau nicht möglich.
3. **Ungleicher Start, ungleiche Konvergenzgeschwindigkeit.** SBP startet mit d-Saat (`--dw 0.8`, siehe unten), Slater vom Fermisee. Die Trainingskurven
   auf 10×10 (MC-Mittel über 10 bzw. 25 Iterationen) [P, `data/nqs/slater/v/s1010.out`, `data/nqs/q1212b/v5090b/g1010_A0.out`, `b1010.out`]:

   | Iteration | 100 | 150 | 200 | 250 | 300 | 400 |
   |---|---|---|---|---|---|---|
   | Slater s1010 (300 it, Abklingen ab 200) | −76,19 | −76,29 | −76,42 | −76,67 | −76,72 (Endauswertung −76,723) | – |
   | SBP g1010_A0 (400 it, Abklingen ab 300) | −72,71 | −74,22 | −75,16 | −76,10 | −76,57 | −77,12 (Endauswertung −77,148) |
   | SBP b1010 (300 it, wie s1010) | −72,93 | −74,05 | −74,82 | −75,89 | −76,19 (Endauswertung −76,196(20), varE 12,1) | – |

   Der Slater-Zustand ist nach ~100 Iterationen fast auf seinem Plateau (−76,2 … −76,4 bei konstanter Lernrate), der SBP-Zustand fällt bei 300
   Iterationen noch steil (~0,15 pro 25 Iterationen) und liegt mit 100 Iterationen mehr schon 0,43 unter dem Slater-Endwert. **b1010 endet nach
   300 Iterationen mit −76,196(20) über s1010 (−76,723(17)) und mit größerer Varianz (12,1 gegen 9,0) – ein Artefakt der Trainingslänge, kein
   Variationsergebnis** (Nachtrag 14.12., 00:20). Vergleichbar ist nur das, was beide Ansätze bei Konvergenz erreichen; beide Läufe sollten bis zur
   Sättigung (≥ 800–1000 Iterationen, gleiche Abklingphase) fortgesetzt werden.
   Selbst dann gilt Punkt 1: Ein Unterschied von 0,4–0,5 auf 10×10 (4–5 milli-$t$ pro Platz) ist größer als jede plausible Kondensationsenergie
   (< 1 milli-$t$, Gull & Millis 2012; Hg-spezifisch ~0,1 meV laut Ohgoe et al. 2020) und misst daher eher die *Ausdruckskraft* der Ansätze für andere
   Korrelationen als die Paarung.

   Zur Saat [R, aus `code/nqs_sbp.py`, `f0_init`]: `--dw 0.8` setzt $\Delta_k=0{,}8(\cos k_x-\cos k_y)$, also eine Maximallücke von $1{,}6\,t$ – rund
   20-mal die ARPES-Lücke von Hg1201. Der projizierte BCS-Startzustand hat damit starke langreichweitige Paarung, und das Training baut sie ab
   (in g105_A0 ist $f_0$ am Ende fast null, die Paarung sitzt im Backflow [P]). Ob das Plateau ein Gleichgewichtswert oder ein noch nicht abgebauter
   Rest der Saat ist, wurde nie gemessen: $P_d$ entlang des Trainings (Saat, 150, 300, 600, … Iterationen) würde das zeigen. Die 10×10-Daten
   (Nachtrag unten) sprechen eher gegen einen Saatrest: Das Plateau ist nach 300 Iterationen (b1010) kleiner als im länger trainierten Joint-Zustand.
4. **Die Kleinstcluster trennen nicht.** 4×4 und 6×3 haben keinen Abstand, auf dem ODLRO von kurzreichweitiger Paarung unterscheidbar wäre; beide Ansätze
   liegen auf 6×3 1,5 % daneben [P]. Diese Tests prüfen die Implementierung, nicht die Physik.

![Abb. 1 des Gutachtens: Trainingsverlauf Slater gegen SBP auf (a) 10×10 und (b) 12×12 (gleiches Protokoll, außer g1010_A0 mit 400 it); (c) Paaramplitude pro Bindung im Vergleich mit der Literatur. Skript: `abb/review/plot_review_fig1.py`.](abb/review/review_fig1.png){width=100%}

**Ergebnismatrix – was ein Ausgang bedeuten würde [U]**

| Energie (gleiches Protokoll, konvergiert) | Slater-$P_d(r_{\max})$ | Schluss |
|---|---|---|
| Slater ≤ SBP | klein | Paarung energetisch nicht nötig → Plateau nicht belastbar |
| Slater ≤ SBP | ähnlich groß | starkes Indiz für echte Paarkorrelationen (bemerkenswert!) |
| SBP < Slater um > Varianzstreuung | klein | schwaches Indiz für Paarung; Streifenzweig nicht getestet |
| SBP < Slater, beide mit Plateau | – | Paarung robust gegen den Ansatz, Streifen weiter offen |

**Stand der Gegenprobe auf 10×10 (Nachtrag 14.12., 00:30) [P, ausgewertet mit `code/pd_wick.py`].**

| Zustand | Iterationen | $E$ | varE | $P_d(4,0)$ / $P_d(5,0)$ | $P_d(0,4)$ / $P_d(0,5)$ |
|---|---|---|---|---|---|
| Slater s1010 | 300 | −76,723(17) | 9,0 | 0,0005(8) / −0,0007(7) | −0,0006(15) / 0,0001(10) |
| Slater s1010c (+200 it, lr 0,005; Nachtrag 06:00) | 500 | −76,829(16) | 7,6 | – | – |
| SBP b1010 (gleiches Protokoll) | 300 | −76,196(20) | 12,1 | 0,0039(7) / 0,0033(8) | 0,0034(9) / 0,0048(11) |
| SBP g1010_A0 | 400 | −77,148(13) | 10,4 | – | – |
| SBP Joint j1010 | 400 | −77,437(12) | 8,1 | 0,0083(9) / 0,0063(11) | 0,0093(28) / 0,0092(23) |

Der Slater-Zustand hat kein Plateau ($|P_d(r\ge4)|\lesssim0{,}001$; nur kurzreichweitig, $V(3,0)=0{,}0047(9)$), die SBP-Zustände eines von 0,004
(b1010) bzw. 0,006–0,009 (Joint). **Bemerkenswert: Der SBP-Zustand b1010 hat ein klares Plateau, obwohl er energetisch 0,53 *über* dem plateaufreien
Slater-Zustand liegt.** Das Plateau wird also nicht durch die Energie erzwungen, sondern kommt mit dem Ansatz. Innerhalb der SBP-Familie wächst es
dagegen mit sinkender Energie/Varianz (b1010: varE 12,1, ~0,004; Joint: varE 8,1, ~0,008) – Paarung ist innerhalb des Paarprodukt-Raums
energetisch günstig. Die beiden Familien laufen in der Auftragung gegen die Varianz bisher nicht aufeinander zu.
Energetisch liegt Slater bei gleichem kurzem Protokoll 0,53 *unter* SBP, die länger trainierten SBP-Zustände liegen 0,43 bzw. 0,71 *unter* Slater.
Nach der Ergebnismatrix ist das bestenfalls die Zeile „SBP < Slater, Slater ohne Plateau“: ein schwaches Indiz für Paarung, solange
(a) Slater nicht ebenso lange trainiert ist (inzwischen erledigt: s1010c fällt um nur noch 0,11 auf −76,829, bleibt also 0,32 über g1010_A0 und
0,61 über Joint, **bei kleinerer Varianz als g1010_A0**), (b) die Unterschiede von 3–6 milli-$t$ pro Platz weit über der Kondensationsenergie
(< 1 milli-$t$) liegen, also eher die Ausdruckskraft der Ansätze für *andere* Korrelationen messen, und (c) genau dieses Muster – Slater ohne Plateau
bei nahezu gleicher Energie – bei Viteritti et al. ohne Symmetrieprojektion ebenfalls auftritt und dort *nicht* die Physik war [L]. Der Test hat damit
das erwartete, aber kein entscheidendes Ergebnis.

**Nachtrag 14.12., 04:50: Slater 12×12 (AP/AP 64+64, 500 Iterationen, Protokoll wie g1212_A0) [P].** s1212: $E=-107{,}465(21)$, varE 13,0
($-0{,}7463$ pro Platz) gegen SBP g1212_A0 (500 it) $-109{,}013(13)$, varE 10,3, und g1212_A0b (+200 it) $-109{,}169(13)$. Anders als auf 10×10 liegt
SBP hier bei jeder Iteration ≥ 50 tiefer (Iteration 150: −107,28 gegen −106,29; 300: −108,48 gegen −106,94); bei gleicher Iterationszahl beträgt der
Abstand **1,55, also 11 milli-$t$ pro Platz** (Vorbehalte: s1212 mit 2048 statt 4096 Samples pro Schritt und am Ende noch um ~0,4 pro 100 Iterationen
fallend). Paarkorrelation (pd_s1212, ausgewertet mit `code/pd_wick.py` [R]):

| Zustand | $E$ | $P_d(4,0)$ / $(5,0)$ / $(6,0)$ | $P_d(0,4)$ / $(0,5)$ / $(0,6)$ |
|---|---|---|---|
| Slater s1212 (500 it) | −107,465(21) | 0,0006(7) / 0,0008(10) / 0,0008(9) | −0,0002(8) / 0,0002(10) / 0,0008(6) |
| SBP g1212_A0b (700 it) [P] | −109,169(13) | 0,0059(9) / 0,0058(7) / 0,0078(29) | – / 0,0048(13) / 0,0053(6) |

Wie auf 10×10: kein Plateau im Slater-Zustand (Mittel über $r\ge4$ ≈ 0,0005(3), höchstens ein Zehntel des SBP-Werts), kurzreichweitig dagegen
ähnlich ($V(2,0)=0{,}013$, $V(0,2)=0{,}011$).

Lesart [U]: Ein Vorsprung dieser Größe ist 10- bis 50-mal größer als jede plausible Kondensationsenergie und kann deshalb nicht die Energie der
langreichweitigen Paarung sein. Die naheliegende Erklärung ist kurzreichweitig: Ein Paarprodukt stellt Singulett-Korrelationen auf Nachbarbindungen
(RVB-artig, Energieskala $J\approx0{,}5\,t$ pro Bindung) direkt dar, während der Slater-Jastrow-Backflow-Ansatz sie über Jastrow und Backflow erst
aufbauen muss; dazu passt, dass $V(2,0)$ in beiden Ansätzen groß ist (0,016 bzw. 0,020 auf 10×10), das Plateau aber nur im Paarprodukt. Außerdem ist die
Slater-Variante des Projekts eingeschränkt ($\Phi_{im}=e^{ik_m r_i}(1+y_i\cdot B_m)$: multiplikative Modulation fester ebener Wellen), also vermutlich
weniger ausdrucksstark als die frei gelernten Backflow-Orbitale in Gu et al. oder Viteritti et al. Der Energievergleich zeigt damit vor allem, dass SBP der
bessere Ansatz für dieses Problem ist – nicht, dass der Grundzustand ODLRO hat.

**Was die Gegenprobe ausschließt und was nicht [U].** Ausgeschlossen ist, dass das Plateau ein Artefakt des Schätzers oder des Transformer-Backflows
ist: Derselbe Transformer und derselbe Schätzer geben ohne Paarfunktion null (das ist die Deutung des Projekts vom 14.12., der ich zustimme).
*Nicht* ausgeschlossen ist der Bias des Paarprodukts selbst – im Gegenteil, b1010 zeigt, dass das Plateau auch dort auftritt, wo der Paarzustand
variationell schlechter ist als der ungepaarte. Ebenfalls offen bleiben der Streifenzweig (beide Ansätze sind translationsinvariant) und die
Endlichkeit. Nach s1010c beträgt der konvergierte Abstand auf 10×10 0,32–0,61, also 3–6 milli-$t$ pro Platz.

### 3.4 Zur Gesamtbewertung der Gegenprobe im Logbuch (14.12., 06:00)

Das Projekt folgert aus der abgeschlossenen Gegenprobe (Logbuch 14.12., 06:00): (1) das Plateau ist kein Mess- oder Backflow-Artefakt; (2) der Paarzustand
ist auf allen vier Clustern tiefer (4×4 0,0004, 6×3 0,001, 10×10 0,003–0,006, 12×12 0,011 $t$ pro Platz), der Vorsprung wächst mit $L$, „das spricht für
eine echte Kondensationsenergie im thermodynamischen Limes“; (3) ein d-Wellen-supraleitender Grundzustand sei damit im Rahmen dieser Ansätze
bevorzugt und $\rho_s(0)$ aus SBP „die Steifigkeit eines echten SC-Zustands, die Kette steht auf diesem Glied“; mit den Vorbehalten (a) variationell,
(b) Betrag nicht geprüft, (c) Anstieg mit $L$ bei 16×8 bestätigen.

Punkt (1) und die Vorbehalte (a)–(c) teile ich. **Den Punkten (2) und (3) widerspreche ich [U]:**

- **Die Größe des Vorsprungs spricht gegen Kondensationsenergie, nicht dafür.** 3–11 milli-$t$ pro Platz sind 1,4–5 meV pro Platz. Die
  Kondensationsenergie des Hubbard-Modells wird auf $<10^{-3}\,t$ geschätzt (Gull & Millis 2012, über Chen et al.), für Hg1201 auf ~0,1 meV
  (Ohgoe et al. 2020); optisch ist die supraleitungsbedingte Änderung der kinetischen Energie ~0,5 meV pro Cu (van Heumen et al. 2007) [L]. Der Vorsprung
  ist also 10- bis 50-mal größer als jede plausible Kondensationsenergie. Die im Logbuch genannten „0,002–0,01 $t$ pro Platz aus VMC“ (aus dem Gedächtnis)
  sind genau die Größenordnung, für die Gutzwiller-VMC lange kritisiert wurde, weil der ungepaarte Vergleichszustand schlechter dargestellt war [U].
  Ein Unterschied dieser Größe misst die Ausdruckskraft der Ansätze (kurzreichweitige Singuletts), nicht die Energie der langreichweitigen Ordnung.
- **Das Anwachsen mit $L$ ist nicht trennscharf.** Auf 4×4 sind beide Ansätze fast exakt (der Abstand ist durch ihre kleinen absoluten Fehler begrenzt),
  auf 6×3 liegen beide 1,5 % daneben; auf 12×12 ist der Slater-Zustand nicht konvergiert und mit halber Samplezahl trainiert. Der Anstieg ist mindestens
  ebenso gut als wachsender Darstellungsfehler der eingeschränkten Slater-Konstruktion zu lesen. Ein Anstieg wäre zwar mit einer Kondensationsenergie
  verträglich, die auf kleinen Clustern durch den Niveauabstand unterdrückt ist; sie müsste dann aber unterhalb von ~1 milli-$t$ sättigen, nicht bei 11.
- **Variationell bevorzugt ist der Paarzustand nur gegenüber diesem Slater-Ansatz.** Der relevante Konkurrent (Streifen, mit oder ohne Paarung) ist in
  keinem der beiden translationsinvarianten Ansätze gut darstellbar. Die kleinere Varianz des konvergierten Slater-Zustands auf 10×10 (7,6 gegen 10,4)
  bei höherer Energie zeigt zudem, dass Energie und Varianz verschiedener Familien nicht dieselbe Rangfolge geben – genau die Lage, in der Viteritti et al.
  vor Schlüssen aus der Energie warnen.
- **Auch bei echtem SC-Grundzustand folgt der Betrag von $\rho_s$ nicht.** Die Projektdaten deuten darauf hin, dass $\rho$ nicht an der Paarung hängt
  (Abschnitt 2.2), und die Paaramplitude der Projektzustände liegt etwa doppelt so hoch wie die Limeswerte der Literatur (Abschnitt 4.2). „Die Kette steht
  auf diesem Glied“ ist deshalb zu stark; richtig ist: Die Gegenprobe schließt ein Mess- und Backflow-Artefakt aus und ist mit einem supraleitenden
  Paarprodukt-Zweig verträglich.

### 3.5 Was die Gegenprobe beweiskräftig machen würde

In aufsteigendem Aufwand [U, Vorgehen nach Viteritti et al. 2026 und Becca/Sorella-Varianzextrapolation]:

1. **Observablen gegen Varianz statt Energie gegen Energie.** Für SBP *und* Slater je 4–5 Zustände zunehmender Qualität (Checkpoints bei 150/300/600/1000
   Iterationen, ggf. $d=48$), an jedem $E$, $\sigma^2/N$, $P_d(r_{\max})$ und – wichtig – **$\rho$ aus dem Strom bei $A=0{,}05$**. Auftragen gegen
   $\sigma^2/N$. Laufen die beiden Ansätze für $\sigma^2\to0$ zusammen, ist der gemeinsame Wert belastbar; laufen sie auseinander, ist die Frage mit
   diesen Mitteln nicht entscheidbar – auch das ist ein Ergebnis.
2. **$\rho_{\rm Slater}$ gegen $\rho_{\rm SBP}$.** Das ist der direkteste Test für die *Zielgröße*. Ein Slater-Zustand ist ein Metall mit $D>0$; der
   Vergleich beziffert, wie stark $\rho$ vom Ansatz abhängt. Kosten: je eine Twist-Fortsetzung (200 it) + Strom-Auswertung.
3. **Punktgruppenprojektion** auf quadratischen Clustern (C$_{4v}$, 8 Elemente, Kosten ×8 pro Auswertung). Bei Viteritti et al. und Rende et al. ist sie
   der Schritt, der die Ansätze zusammenführt. Translationen sind in beiden Projekt-Ansätzen schon enthalten.
4. **Paar-Dichtematrix bzw. Paar-Strukturfaktor.** ODLRO heißt: größter Eigenwert von $\langle\Delta^\dagger_b\Delta_{b'}\rangle$ wächst $\propto N$ (Yang 1962).
   Für translationsinvariante Zustände sind die Eigenvektoren ebene Wellen; der Test reduziert sich auf den Paar-Strukturfaktor
   $S_d(q)=\sum_r e^{iqr}P_{bb'}(r)$ (2×2 Bindungsorientierungen) – also $P$ für *alle* Abstände $r$, nicht nur für einige wie bisher: $S_d(0)/N$ gegen $N$
   und $S_d(0)$ gegen $S_d(q\neq0)$. Liang (arXiv:2609.22618) findet mit (nicht symmetrischem) Tensor-Backflow bei $t'=-0{,}2$ auf 12×12 und 16×16 *keinen*
   extensiven Eigenwert, sondern mehrere fast entartete Moden [L]; Roth et al. (2025) benutzen impulsaufgelöste Paarkorrelationen gerade, um
   Endlichkeitseffekte schwach gebundener Paare zu mildern [L, Abstract]. Schärfer als ein Plateau-Mittelwert; Kosten: $4N$ Korrelatoren pro Zustand mit dem
   vorhandenen dünnen Schätzer, grob 1–3 GPU-Stunden auf 12×12 [U].
5. **Gleich starke Gegenansätze.** Der Slater-Gegenansatz sollte mindestens so ausdrucksstark sein wie SBP, sonst misst der Vergleich die Ansatzqualität
   (12×12: 11 milli-$t$ pro Platz Abstand). Möglich: frei gelernte, translationsäquivariante Backflow-Orbitale statt multiplikativ modulierter ebener
   Wellen; besser ein Pfaffian (enthält Slater und AGP als Grenzfälle) oder eine Hidden-Fermion-Determinante (Moreno et al. 2022). Erst wenn
   verschieden voreingenommene Ansätze bei abnehmender Varianz auf dasselbe Plateau laufen, ist ODLRO plausibel.
6. **Streifenzweig zulassen** (Positionskodierung oder ortsabhängige Einbettung, auf einem kommensurablen Cluster wie 16×8 oder 16×16). Rende et al. zeigen,
   dass solche Ansätze in lokalen Minima hängen bleiben; für einen fairen Test bräuchte man mehrere Saaten. Teuer; nur sinnvoll, wenn 1–4 kein klares Bild geben.

---

## 4. Vergleich mit der Literatur

### 4.1 Variationsgenauigkeit

**V-Score-Konvention [L/R].** Das Projekt rechnet „V = N·varE/E²“. Die varbench-Definition (Wu et al., Science 386, 296 (2024), Gl. 1 und S22) ist
$V=N_e\,{\rm Var}(E)/(E-E_\infty)^2$ mit $E_\infty=U N_\uparrow N_\downarrow/N_s$ (Energie bei unendlicher Temperatur) und $N_e$ = Teilchenzahl. Für
$U=8$, $n\approx0{,}88$ ist $E_\infty\approx1{,}55$ pro Platz; die Projektwerte sind daher nicht mit varbench vergleichbar und etwa zehnmal größer:

| Zustand | $E/N_s$ | $\sigma^2/N_s$ | V (Projekt) | V (varbench) [R] |
|---|---|---|---|---|
| 4×4 7+7 SBP | −0,9003 | 0,011 | 0,013 | 0,0016 |
| 4×4 7+7 Slater | −0,9000 | 0,035 | 0,043 | 0,0051 |
| 12×6 Hg (th126_A0c_cy2) | −0,8114 | 0,064 | 0,097 | 0,0105 |
| 16×8 Hg (fh168_A0) | −0,8393 | 0,062 | 0,087 | 0,0101 |
| 10×10 Joint | −0,7744 | 0,081 | 0,135 | 0,0132 |
| 10×10 SBP einzeln (400 it) | −0,7715 | 0,104 | 0,174 | 0,0170 |
| 10×10 Slater (300 it) | −0,7672 | 0,090 | 0,152 | 0,0147 |
| 12×12 SBP (g1212_A0b) | −0,7581 | 0,070 | 0,121 | 0,0113 |
| 12×12 Slater (s1212, 500 it) | −0,7463 | 0,090 | 0,162 | 0,0148 |
| 10×15 (t1015) | −0,7727 | 0,082 | 0,137 | 0,0134 |
| Rende et al. 2026, SBP 12×12, $t'=-0{,}2$ | −0,74425 | 0,035 | – | 0,0059 |
| Rende et al. 2026, SBP 24×24 | −0,74397 | 0,054 | – | 0,0091 |
| Viteritti et al. 2026, Pfaffian T+R, 8×8 | −0,75058 | 0,016 | – | 0,0027 |
| Chen et al. 2026, NN-GPEPS 16×16, $t'=0$ | −0,7601 | 0,013 | – | 0,0022 |

Die Energien sind wegen $t''$ und anderer Dichte nicht direkt vergleichbar, die Varianzen schon in der Größenordnung: **Die Projektzustände haben
etwa die doppelte Varianz pro Platz des Original-SBP und das 3- bis 5-Fache der besten Zustände.** Mit der linearen Energie-Varianz-Beziehung aus
Viteritti et al., Tab. I ($E\approx-0{,}7537+0{,}20\,\sigma^2/N$ auf 8×8 [R]) wäre der Energiefehler bei $\sigma^2/N=0{,}07$ etwa 0,014 $t$ pro Platz,
beim Original-SBP etwa 0,007. Die Extrapolation über einen so großen Varianzbereich ist grob; die Größenordnung (~10 milli-$t$) deckt sich aber mit
dem eigenen Vergleich des Projekts gegen LeBlanc et al. 2015 bei $t'=0$ (0,5–1,3 % über dem Limes) [P].

**Aufwand [L].** Original: $d=72$, 8 Schichten, 12 Köpfe, $P\approx5\cdot10^5$, $M=12\,288$ Samples, ~$10^4$ Schritte, MARCH-Optimierer,
C$_{4v}$-Projektion, insgesamt 7000 H200-GPU-Stunden. Projekt: $d=32$, 4 Schichten, $P\approx4\cdot10^4$, 2048–4096 Samples, 300–700 Schritte,
~10–30 GPU-Stunden pro Cluster. Das Projekt betreibt also eine „Sparversion“ des SBP. Das ist kein Vorwurf, aber es setzt die Grenze dessen, was die
Zustände entscheiden können.

### 4.2 Paarungsamplitude im Vergleich

Umrechnung [R]: Projekt $P_d=\langle D^\dagger D\rangle$ mit $D=\tfrac12\sum_\delta s_\delta b_\delta$, $b=(c c-c c)/\sqrt2$ → $P_d^\infty=4\Delta_b^2$.
Xu et al., Rende et al., Chen et al.: $\Delta_{SC}=\Delta_b$ (Paaramplitude pro Bindung, gleiche Singulett-Normierung; Xu SM Gl. 9, Rende Gl. 9–11).
Schmid et al.: $\Delta_d=\sum_\delta f_d b_\delta$, $F_{SC}=\sqrt{\bar P_d^\infty}=4\Delta_b$ (Gl. 4–8).

| Arbeit | Modell | Methode | $\Delta_b$ | $P_d$ (Projektkonv.) |
|---|---|---|---|---|
| Xu et al. 2024 [L, SM] | $t'=-0{,}2$, $U=8$, $\delta=1/8$ (1/5) | CP-AFQMC + DMRG, Limes | 0,017(3) (0,016(2)) | 0,0012 |
| Rende et al. 2026 [L] | dto., 12×12 … 24×24 PBC | SBP, $1/L\to0$ | 0,022(1); 12×12: ≈0,036 | 0,0019; 12×12: ≈0,005 |
| Chen et al. 2026 [L] | dto. | NN-GPEPS / Pfaffian / NN-fPEPS | 0,011–0,016 / 0,010 / 0,007 | 0,0002–0,001 |
| Chen et al. 2026 [L] | $t'=0$, $\delta=1/8$ | BCS-Backflow (höher in $E$) / tiefste Zustände | 0,038 / ≈0 | 0,006 / ≈0 |
| Schmid et al. 2023 [L] | ab initio Hg1201, $U/|t_1|=7{,}35$ + $V_n$, $\delta=0{,}146$ | mVMC, $L$=24–36 | ≈0,022 ($F_{SC}\approx0{,}09$) | 0,0020 |
| **Projekt** [P/R] | Hg, $U=8$, $n=0{,}889$ / 0,88 | SBP-Sparversion, 12×12 / 10×15 | **0,037** (keine Extrapolation) | 0,0055 |
| Projekt [P/R] | Hg, $n=0{,}844$ | 16×8 | 0,027–0,034 | 0,003–0,0045 |

**Vorsicht beim Vergleich über Modelle hinweg [L/U].** Ohgoe et al. (2020, Abb. 4, $\delta\approx0{,}167$, $L=30$) finden, dass die vollen $V_n$ die
langreichweitige Paarkorrelation gegenüber „nur $U$“ um fast eine Größenordnung senken. Nimmt man das wörtlich, hätte mVMC im reinen Hubbard-Modell
$F_{SC}\sim0{,}3$, also $\Delta_b\sim0{,}07$ – weit über AFQMC und SBP-Limes (~0,02). Entweder überschätzt auch mVMC die Paarung im reinen Modell, oder
die Hg-spezifischen $t',t''$ machen viel aus; die „Konsistenz mit μSR“ bei Schmid et al. ist deshalb kein strenger Test. Für das Projekt heißt das:
Ein Teil des Unterschieds zum Hg-Wert von Schmid kann Modell (fehlende $V_n$) statt Ansatz sein.

**Lesart [U].** Das Projekt reproduziert den Endlichkeitswert des Original-SBP. Im Limes erwartet man nach allen Referenzen $\Delta_b\approx0{,}01$–0,022,
also 0,3–0,6 des Projekt-Plateaus. Das Verhältnis Projekt/AFQMC in $\Delta_b$ (~2,2) liegt nahe am Verhältnis $\rho_{\rm NQS}/J_{\rm exp}$ (~2,4). Das
sind verschiedene Größen, der Zahlenzusammenfall kann Zufall sein (und nach Abschnitt 2.2 hängt $\rho$ gar nicht an der Paarung); gemeinsam ist nur die
Richtung: Der Paarprodukt-Zweig auf endlichen Clustern ist „zu supraleitend“ und „zu metallisch“.

**Querprobe mit Schmids empirischer Skalierung [R].** Schmid et al. finden über vier Materialien $T_c^{\rm opt}\approx0{,}16\,|t_1|\,F_{SC}$ (Faktor
0,16(1) empirisch angepasst). Für Hg1201 gibt das mit ihren Zahlen 91 K. Mit den Projektzahlen ($t=0{,}461$ eV, $F_{SC}=4\Delta_b$) folgt 127 K aus dem
12×12-Plateau und ~75 K, wenn man den Limesabschlag des Original-SBP überträgt. Das ist eine zweite, unabhängige empirische Eichung; beide
Eichungen (Uemura-artig über $\rho$, Schmid-artig über $F_{SC}$) landen im Bereich 75–175 K.

### 4.3 Streifen gegen homogene Supraleitung: Stand Ende 2026 [L]

- $t'=0$, $U=8$, $\delta=1/8$: breiter Konsens für gefüllte Streifen ohne Supraleitung (Zheng et al. 2017; Qin et al. 2020; Chen et al. 2026); ein nahezu
  homogener d-Wellen-Zustand liegt nur wenige milli-$t$ höher (Chen et al. 2026; ähnlich Sorella VAFQMC nach Chen et al.).
- $t'\approx-0{,}2$, lochdotiert: Supraleitung mit teilgefüllten Streifen (Xu et al. 2024, CP-AFQMC/DMRG; Roth et al. 2025, Pfaffian-NQS), d-Wellen-Supraleitung
  mit Streifenmodulation in den Korrelationen (Rende et al. 2026), Streifen mit endlicher oder verschwindender Paarung (Chen et al. 2026), keine
  Supraleitung auf 8-Bein-Zylindern (Jiang, Devereaux, Kivelson 2026, laut Zitat in Rende et al.), keine extensive Paar-Dichtematrix bis 16×16
  (Liang 2026), halbgefüllte Streifen (Gu et al. 2025, Abstract; laut Rende et al. „pure stripe order“ ohne Supraleitung).
- Mit ab initio Nachbarwechselwirkungen $V_n$: homogener Supraleiter, Streifen stärker unterdrückt als die Paarung (Ohgoe et al. 2020; Schmid et al. 2023,
  Anhang E) – mit mVMC, also ebenfalls mit einem Paarungs-Ansatz.
- Gemeinsame Botschaft (Chen et al., Viteritti et al., Rende et al.): Ergebnisse hängen am Ansatz; nur die Entwicklung der Korrelationen bei
  systematisch sinkender Varianz und der Vergleich verschiedener Ansätze ist belastbar.

**Einordnung des Projekts [U].** Die Projektbefunde (keine Ladungsordnung in $N(q)$, kurzreichweitige AF-Korrelationen, schwacher Hinweis auf
Inkommensurabilität auf 16×8, Plateau in $P_d$) sind genau das, was ein translationsinvarianter Paarprodukt-Ansatz mittlerer Genauigkeit zeigt. Rende et al.
sehen Streifen auf 24×24 nur in $C_s(r)$; die Projekt-$S(q)$ auf 16×8 könnte dasselbe in kleinerem Maßstab sein.

### 4.4 Hg1201-spezifische ab initio Arbeiten [L]

- Ohgoe, Hirayama, Misawa, Ido, Yamaji, Imada, PRB 101, 045124 (2020): Phasendiagramm von HgBa$_2$CuO$_{4+y}$ aus dem ab initio Hamiltonian (mVMC),
  Supraleitung über einen weiten Dotierbereich, konkurrierend mit Ladungsperiode-4/Spinperiode-8-Streifen nahe $\delta\approx0{,}1$; Nachbarwechselwirkungen
  entscheidend für die Supraleitung.
- Schmid, Morée, Kaneko, Yamaji, Imada, PRX 13, 041036 (2023): vier Materialien; $F_{SC}$ wird vor allem von $U/|t_1|$ gesteuert, $|t_2/t_1|$ hat kaum
  Einfluss (≤10 % in $F_{SC}$, keine systematische Korrelation mit $T_c^{\rm opt}$); $T_c^{\rm opt}\approx0{,}16|t_1|F_{SC}$; Ordnungsparameter „konsistent mit
  μSR-Superfluiddichte“ (über eine grobe Beziehung $F_{SC}=\sqrt{2n_s}$, $m^*/m_0\sim5$).
- Morée, Yamaji, Imada, PRR 6, 023163 (2024): Hg1223 unter Druck, kuppelförmiges $T_c(P)$ aus Änderungen von $t$ und $U$ [L, Suchergebnis].
- Kaneko, Imada, arXiv:2606.08181 (2026): Hg1223 unter Druck, ab initio [nur Titel/Suchergebnis gesehen].
- Cui et al. (Chan-Gruppe), DMET ab initio, im Projekt schon zitiert [P].

**Bedeutung für das Projekt [U].** Die Imada-Gruppe macht im Grunde dieselbe Kette (Struktur → ab initio Hamiltonian → Variationslösung → $T_c$ über
eine empirische Skala), mit $V_n$, größeren Gittern ($L$ bis 36) und Größenextrapolation – aber mit $F_{SC}$ statt $\rho_s$. Das Projekt sollte sich
ausdrücklich dazu positionieren: Was bringt $\rho_s$ (physikalisch direkter mit $T_c$ verknüpft, Emery–Kivelson) gegenüber $F_{SC}$? Und es sollte ihren
Hamiltonian (Tab. I von Schmid et al.) als zweiten Modellpunkt rechnen.

### 4.5 Materialtrend $T_c$ gegen $t'$

Pavarini et al. (2001) fanden eine Korrelation von $T_c^{\max}$ mit dem Reichweiteparameter $r\sim|t'/t|$ [G für die Details]; Sakakibara et al. (2010)
erklären Hg gegen La über die $d_{z^2}$-Beimischung [P, nachvollzogen]; Schmid et al. (2023) sehen dagegen keinen systematischen Einfluss von $|t_2/t_1|$
auf $F_{SC}$, sondern von $U/|t_1|$ [L]. DMRG auf schmalen Zylindern liefert für $t'<0$ je nach Breite Verstärkung oder Unterdrückung
(Jiang–Devereaux 2019; Chung et al. 2020, im Projekt gelesen) [P/L]. **Ein Materialvergleich über $t'$ allein ist nach heutigem Stand nicht gut
motiviert; $U/t$ und $V_n$ sind mindestens so wichtig [U].**

### 4.6 Optische Daten als Querprobe für $\rho$ [L/R]

Van Heumen et al. (PRB 75, 054522 (2007), optimal dotiertes Hg1201, $T_c=97$ K) geben aus der In-plane-Optik: suprafluide Plasmafrequenz
$\omega_{ps}=9600\pm400$ cm$^{-1}$ (10 K) und für den Normalzustand bei 300 K einen Drude-Anteil mit $\omega_p=1{,}5$ eV, $\Gamma=0{,}13$ eV
(Drude-Lorentz-Anpassung); Homes' Gesetz ist erfüllt [L, über ar5iv]. Mit $\lambda=c/\omega_p$ und derselben Formel wie für $J$ umgerechnet [R]:

| Größe | $\lambda$ | Steifigkeits-Äquivalent | Projekt-Gegenstück |
|---|---|---|---|
| suprafluides Gewicht $\omega_{ps}$ (10 K) | 166 nm | 0,040 $t$ (passt zu $J$ aus μSR/NMR, 0,046) | $\rho_{\rm NQS}\approx0{,}11$ |
| Drude-Gewicht des Normalzustands (300 K, Anpassung) | 132 nm | 0,064 $t$ | $D$ des NQS-Zustands ≈0,11 |
| Band (frei, Hg-Dispersion, $n=0{,}86$) | – | 0,257 $t$ | 0,257 |

(Die Plasmafrequenz der erweiterten Drude-Analyse, ≈16 500 cm$^{-1}$, ist dort eine Normierungskonvention – „so gewählt, dass $m^*/m_b$ bei ~1 eV gegen 1
geht“ – und taugt nicht als Spektralgewicht; ich verwende sie deshalb nicht.)

Damit lässt sich der Faktor 2,4 grob zerlegen [U, Größenordnung, die Drude-Lorentz-Trennung ist modellabhängig]:

- **Schon das Drude-Gewicht des Normalzustands ist im Material ~1,7-mal kleiner** als das $D$ des NQS-Zustands (0,064 gegen 0,11; bei $T_c$ etwas
  mehr als bei 300 K, weil niederenergetisches Gewicht beim Abkühlen meist zunimmt [G]). Der NQS-Zustand ist also kohärenter bzw. metallischer als das
  Material – das spricht für Modell- oder Zweigfehler, nicht für eine Feinheit der Übersetzung $D\to D_s$.
- **Im Material kondensiert ~60 % des Drude-Gewichts** ($J_s/D_N\approx0{,}63$ gegen 300-K-Drude). Das ist der Posten „$D$ gegen $D_s$, Inkohärenz,
  Unordnung“; er macht den Rest von ~1,5 aus.

Diese Zerlegung ist billig und unabhängig von der Supraleitungsfrage. Sie legt nahe, dass etwa die Hälfte des Fehlers (im Logarithmus) im Drude-Gewicht
des Modellzustands selbst liegt (Korrelationsstärke $U/t$, $V_n$; homogener statt gestreifter Zweig) und die andere Hälfte in der Übersetzung
$D\to D_s$. Ein Vergleich der *kinetischen Energie* mit der Summenregel wäre dagegen nicht sauber: $\langle -K\rangle$ des Einbandmodells enthält auch
Übergänge ins obere Hubbard-Band bei $\omega\sim U\approx3{,}7$ eV, die im Material mit Ladungstransfer-Anregungen vermischt sind.

---

## 5. Empfehlungen (priorisiert)

Kosten grob in GPU-Stunden einer 4080/5090-Klasse (10×10 ≈ 12 s/it bei 2048 Samples auf der 4080 [P: s1010 300 it in ~1 h], 12×12 ≈ 20 s/it auf der 5090).
**Minimalprogramm [U]:** Punkte 1–11 zusammen ≈ 3–4 GPU-Tage auf gemieteten 4080/5090 (bei den bisherigen vast-Preisen von ~0,4–0,5 $/h also
grob 30–50 $) und wenige Tage Auswertung. Danach ist klar, ob $\rho$ vom Ansatz, vom Budget oder vom Modell dominiert wird – und damit, ob sich
Punkte 12–16 lohnen.

### Priorität 1 – sofort, ohne oder mit sehr wenig Rechnung

1. **Darstellung.** In `weg_hg1201_tc.md`: $\rho$ als „Drude-Gewicht des translationsinvarianten Paarprodukt-Zweigs auf endlichen Clustern“, das
   Ergebnis als „$T_c$ des homogenen d-Wellen-Zweigs“ (obere Abschätzung), Band $c_d\in[0{,}3;0{,}5]$. Die einseitigen Fehler (Zweig, $D$ statt $D_s$)
   und die Negativkontrolle $t'=0$ (Abschnitt 3.2, Punkt 6) ausdrücklich nennen.
2. **Abbruchkriterium D** (27.11.) offen als „nicht erfüllt“ markieren und begründen, warum trotzdem weitergerechnet wird.
3. **V-Score** auf die varbench-Definition umstellen (Abschnitt 4.1).
4. **Herkunft von $U/t$** korrigieren (8,6 gehört zu $t=0{,}509$ eV, nicht zu 0,461).
5. Ergebnisse der Slater-Gegenprobe nicht als Energievergleich allein auswerten und b1010 nicht nach 300 Iterationen gegen s1010 stellen (Abschnitt 3.3).
6. **Optik statt nur $\lambda$ als Vergleich** (Abschnitt 4.6): $\rho$ gegen das suprafluide *und* das normale Drude-Gewicht von Hg1201 stellen
   (van Heumen et al. 2007; weitere Hg1201-Optik bei Bedarf in der Literatur suchen). Keine Rechnung nötig.
7. **Strom-Schätzer bei $U=8$ gegen ED prüfen** (Abschnitt 2.2, Punkt 6): `--current` an den vorhandenen 4×4-5+5-Twistzuständen
   (p44n5_A0.1/A0.2, ED-Steigung bekannt; **von mir erledigt: +4–5 %**, Abschnitt 2.2) und $J$ entlang des Trainings eines Twistzustands auf
   16×8 oder 12×12 (alle 50 Iterationen; konvergiert $J$ von oben?). Letzteres ~1 GPU-Stunde.

### Priorität 2 – Gegenprobe beweiskräftig machen (~1–2 GPU-Tage)

8. **Eichpunkt gegen Rende et al.:** 12×12 PBC, $t'=-0{,}2$, $t''=0$, 63+63 (geschlossene Schale, Lücke 0,20 [R]). Gleiches Protokoll wie g1212.
   Vergleich mit $E/N=-0{,}74425$, $\sigma^2/N=0{,}035$ (dort nach C$_{4v}$-Projektion und weiteren $2\cdot10^3$ Schritten) und $C_p(r)$ aus Abb. 4. Das kalibriert die eigene Sparversion gegen das Original, misst den
   Effekt des Budgets auf $P_d$ und liefert den Abstand zu einem publizierten Limeswert. ~6–10 h auf einer 5090.
9. **Varianzaufgelöste Observablen** für SBP und Slater auf 10×10 (die Läufe s1010/b1010 existieren): Fortsetzung bis ~1000 it mit *aufbewahrten*
   Checkpoints (bisher wird `tag.ckpt` überschrieben), an 4–5 Punkten $E$, $\sigma^2/N$, $P_d(r_{\max})$, $\rho_x$ (Strom bei $A=0{,}05$, je 200 it
   Fortsetzung); für SBP zusätzlich $P_d$ der Saat (Iteration 0), um zu sehen, ob das Plateau von oben abgebaut wird und noch fällt. ~1,5 GPU-Tage.
10. **Paar-Strukturfaktor $S_d(q)$** (alle Abstände, beide Bindungsorientierungen) an den vorhandenen 12×12-/10×15-Zuständen und an s1212; dazu
   **$P_d$ an th126_A0c_cy2 und fh168_A0**, also an genau den Zuständen, an denen $\rho$ gemessen wurde (prüft die Entkopplung $\rho$ ↔ Paarung,
   Abschnitt 2.2). Zusammen ~4–6 GPU-Stunden.
11. **Spinprojektion in der Auswertung.** Der 16×8-Produktionszustand hat Spinflip-Eigenwert $F=+0{,}74$, also ~13 % ungeraden Spin [P].
   `--spinproj` existiert; Energie, $\rho$ und $P_d$ der Hauptzustände einmal mit Projektion auswerten (Kosten ×2) und, falls sich etwas ändert, die
   Projektion in die Produktion nehmen. Symmetrieprojektion ist in Rende et al. und Viteritti et al. fester Teil des Protokolls [L].

### Priorität 3 – Modellunsicherheit von $\rho$ beziffern (~1–2 GPU-Tage)

12. **$t''$:** 12×12 (oder 10×10) mit $t''/t=0{,}08$ statt 0,18, sonst identisch; $\rho$ und $P_d$.
13. **$V_n$:** Dichte-Dichte-Terme $V_1$–$V_3$ (diagonal, billig im Code) mit dem MACE-Satz von Schmid et al. ($U/|t_1|=7{,}35$, $V_1/|t_1|=1{,}84$, …);
    Vergleich mit $U=8$ ohne $V$. Das testet zugleich die These der Imada-Gruppe (V stabilisiert homogene SC).
14. **$U/t$-Scan** 6 / 8 / 10 an einem Cluster (das war im Plan von Phase D, ist aber nie gerechnet worden).

### Priorität 4 – Größenskalierung

15. Quadratische Reihe mit identischem Protokoll und geschlossenen Schalen, z. B. 10×10 (AP-x), 12×12 (AP/AP), 14×14 (AP/AP 84+84, $n=0{,}857$,
    Lücke 0,185 [R]), eventuell 16×16 (AP/AP 108+108, $n=0{,}844$, Lücke 0,10 [R]); $P_d(r_{\max})$ und $\rho$ gegen $1/L$. 14×14/16×16 je ~1 Tag 5090.
    Nur sinnvoll, wenn Priorität 2 zeigt, dass die Werte nicht vom Budget dominiert sind.

### Priorität 5 – optional

16. **CP-AFQMC als unabhängige Referenz** für Energie und Paarung bei den Hg-Parametern (Pairing-Field-Methode wie Xu et al.). Hoher
    Entwicklungsaufwand (im Projekt auf ~2 Wochen geschätzt); nur wenn das Projekt langfristig weiterläuft. Ob ein frei verfügbarer Code
    (z. B. AFQMCLab von H. Shi) das direkt kann, habe ich nicht geprüft [U].

### Streichen oder ruhen lassen [U]

- QP-Lückenfits auf 12×6/12×12 (Systematik ≫ Signal; das Projekt hat das selbst festgestellt).
- Lokaler Ansatz, Gewichtsübertragung, Faltung als *Physik*-Werkzeug (als Startwert-Trick weiter nützlich).
- Joint-Training als Physik-Aussage (als Optimierungstrick ist es wertvoll: 10×10 0,29 tiefer).
- Byers–Yang, Tangentialmethode, Josephson-DMRG Breite 4, weitere ED auf 4×4/6×3.
- Weitere Verfeinerung von $c_d$.

---

## 6. Neue Ideen (mit Literatur)

1. **Observable–Varianz-Extrapolation als Standardauswertung.** Für jede Zielgröße ($\rho$, $P_d$, $S(q)$) eine Folge von Zuständen zunehmender
   Genauigkeit und Extrapolation $\sigma^2\to0$, getrennt pro Ansatz. Begründung: Viteritti et al. 2026 (Konvergenz verschiedener Ansätze erst unter
   Varianzreduktion), Schmid et al. 2023, Anhang B (Varianzextrapolation mit mVMC+Lanczos+RBM). Ein Lanczos-Schritt ist auf 12×12 mit $t,t',t''$
   teuer (~$10^3$ Verbindungen pro Sample, quadratisch); auf 8×8 wäre er machbar und würde eine zweite Varianzstufe liefern [U].
2. **$\rho$ im Ansatzvergleich als Hauptmessgröße.** Bisher werden Ansätze über Energie und $P_d$ verglichen; für die Kette zählt $\rho$. Ein
   Slater-Zustand hat $D>0$ (Metall), ein Streifenzustand vermutlich kleineres $D$. Die Spreizung von $\rho$ über Ansätze gleicher Energie ist die ehrlichste
   Fehlerangabe für $\rho$, die mit den vorhandenen Werkzeugen erreichbar ist [U].
3. **Nachbarwechselwirkungen $V_n$** ins Modell (Ohgoe et al. 2020, Tab. I: $U=3{,}85$, $V_1=0{,}83$, $V_2=0{,}46$, $V_3=0{,}32$, $V_4=0{,}27$ eV bei
   $t_1=0{,}509$ eV; Schmid et al. 2023, Tab. I). Physikalisch begründet, im Code billig (diagonal), und es verschiebt die Konkurrenz Streifen/Supraleitung
   nach Aussage der Imada-Gruppe zugunsten homogener Supraleitung – also genau dorthin, wo der Projektansatz zuverlässig ist –, senkt aber die
   Paaramplitude stark ($V_1$ zerstört, $V_3$ stellt teilweise wieder her; Ohgoe et al., Abb. 4). Ob $\rho$ mitfällt, ist offen und genau die Frage, die
   für die Kette zählt. Gleichzeitig ein Test, ob $U/t=8$ ohne $V$ eine gute effektive Beschreibung ist (Schüler et al. 2013).
4. **Zweite empirische Eichung über $F_{SC}$.** $T_c\approx0{,}16|t_1|F_{SC}$ (Schmid et al. 2023) ist eine von $\rho$ unabhängige Brücke zum Experiment.
   Beide Wege mit denselben Zuständen zu rechnen, prüft, ob die „zu starke Paarung“ in beiden gleich groß erscheint (Abschnitt 4.2: 127 K gegen 175 K).
5. **Trends statt Absolutwert.** (a) Dotierung: $\rho(p)$ für $p\approx0{,}08$–0,20; experimentell steigt $\rho_s$ in Hg1201 bis $p_c\approx0{,}20$ schnell
   und bleibt dann flach (Panagopoulos et al. 2003) [L, Abstract]. Ein Ansatz, der bei kleinem $p$ kein Absinken von $\rho\propto p$ zeigt, verfehlt die
   Mott-Physik. (b) Druck/Verspannung: Hg1201 hat gemessene $dT_c/dP$ und Dehnungsableitungen (Wang et al., arXiv:1310.0148), die Literatur ist aber
   uneinheitlich (Izquierdo et al., arXiv:1510.03750: Anstieg bis ~5 GPa, dann Unterdrückung durch Ladungs-/Sauerstoffordnung) [L, Abstracts]. Eine
   Kette DFT($P$) → $t(P)$, $U(P)$ → $\rho(P)$ wäre ein Test des Vorzeichens, bei dem $c$ und Teile des Ansatz-Bias herausfallen. (c) Hg gegen La nur mit
   Zweibandmodell (Hirayama et al. 2018, Sakakibara et al. 2010).
6. **Transversale Antwort mit moduliertem Paaransatz.** Die im Projekt schon skizzierte Erweiterung $f_{ij}=f_0(i-j)+e^{iq r_j}f_+(i-j)+e^{-iq r_j}f_-(i-j)$
   würde $D_s$ ohne die Annahme „$D=D_s$“ messen (Kriterien nach Scalapino, White, Zhang 1993 [G]). Das ist der einzige mir bekannte Weg, das Problem
   „Drude gegen Suprafluid“ innerhalb der NQS direkt anzugehen. Aufwand: Codeumbau plus ED-Validierung auf 4×4 mit moduliertem $A$; Signal/Rauschen auf
   12×12 unklar [U].
7. **Twist-Mittelung statt Schalenkorrektur.** Statt $\rho^\infty=f\rho_0^\infty$ aus zwei Clustern: $\rho$ (Strom) über einige Randphasen mitteln,
   wie es bei AFQMC Standard ist (Xu et al. 2024: „crucial to systematically average over different boundary conditions“ [L]; Twist-Mittelung allgemein:
   Lin, Zong, Ceperley 2001 [G]). Im Ansatz sind nur Randphasen 0/π mit festem Paarimpuls auf dem $k$-Gitter vorgesehen; allgemeine Randphasen
   bedeuten im Paarbild einen Suprastrom bzw. paarbrechende Verstimmung. Machbar wären die vier Kombinationen P/AP × P/AP auf demselben Gitter (ggf.
   mit offener Schale) als Minimalversion; das kostet ×4 und ersetzt die Annahme, dass $f$ größenunabhängig ist [U].
8. **Kondensationsenergie als Plausibilitätsgrenze.** Gull & Millis (2012) schätzen die Kondensationsenergie im Hubbard-Modell auf $<10^{-3}\,t$ pro Platz
   [L, laut Zitat in Chen et al.]. Jede Aussage „SBP liegt tiefer als Slater, also Supraleitung“ muss Energiedifferenzen unterhalb dieser Skala auflösen.
   Das ist ein einfaches Kriterium für die Auswertung der Gegenprobe.
9. **Materialreihe mit fertigen ab initio Hamiltonians.** Schmid et al. (2023, Tab. I) geben einheitlich hergeleitete Einband-Hamiltonians für CaCuO₂,
   Hg1201, Bi2212 und Bi2201 ($T_c^{\rm opt}$ von ~10–40 K bis ~110 K). Dieselbe NQS-Kette (gleiches Protokoll, gleiche Cluster) auf alle vier
   angewandt, ergibt Verhältnisse $\rho_{\rm A}/\rho_{\rm B}$, die man mit μSR-Verhältnissen und $T_c$-Verhältnissen vergleichen kann – bei
   Verhältnissen kürzen sich $c$, ein Teil des Ansatz-Bias und die Einheit $t$ teilweise. Das ersetzt den zurückgestellten Hg/La-Vergleich durch eine
   Reihe ohne eigenes Herunterfalten und ohne das fragwürdige Einbandmodell für La [U]. Vorbehalt: Bi-Verbindungen haben strukturelle
   Modulationen, Schmid et al. geben dafür Parameterbereiche an [L].
10. **Exakte Eichung von $c_d$ in einem vorzeichenfreien d-Wellen-Modell.** Das Spin-Fermion-Modell nahe einem antiferromagnetischen kritischen Punkt
   ist QMC-zugänglich ohne Vorzeichenproblem und zeigt d-Wellen-Supraleitung mit Knoten; $T_c$ wurde dort über die KT-Bedingung an $\rho_s(T)$
   bestimmt (Berg, Metlitski, Sachdev, Science 338, 1606 (2012); Schattner, Gerlach, Trebst, Berg, PRL 117, 097002 (2016) [G]). Dort ließe sich
   $c_d=T_{KT}/\rho_s(0)$ exakt messen und mit dem effektiven Modell des Projekts vergleichen. Niedrige Priorität, weil $c$ nicht der Engpass ist [U].

---

## 7. Grenzen dieses Gutachtens

- Keine eigenen NQS-Trainings oder DQMC-Rechnungen (nur Auswertungen vorhandener Zustände); die übrigen Projektzahlen sind aus Notizen und
  Ausgabedateien übernommen. Die DQMC-Eichung und die DFT-Rechnung
  habe ich nicht nachvollzogen, nur ihre Darstellung geprüft.
- Vom Code habe ich nur den Ansatz (`SBP`, `--slater`), die Saat, den Paarschätzer und den Stromoperator in `code/nqs_sbp.py` sowie `code/pd_wick.py`
  gelesen; keinen vollständigen Code-Review.
- Literaturzahlen: Die 12×12…24×24-Werte von Rende et al. sind aus der Abbildung abgelesen (±0,001). Die Umrechnung der Paaramplituden setzt voraus,
  dass alle Arbeiten dieselbe Singulett-Normierung pro Bindung meinen (bei Xu, Rende, Chen, Schmid aus den Formeln geprüft).
- Die Zerlegung des Faktors 2,4 über die Optik (4.6) stützt sich auf eine einzige Messung, auf eine modellabhängige Drude-Lorentz-Trennung bei 300 K
  und auf grobe Umrechnungen von Plasmafrequenzen in Steifigkeiten; sie ist eine Größenordnungsaussage.
- Die Energie-Varianz-Steigung stammt aus 8×8 bei $t'=-0{,}2$ und wird auf andere Cluster und $t''\neq0$ übertragen.
- Mehrere neue Arbeiten (Rende, Viteritti, Chen, Liang 2026) sind Preprints ohne Begutachtung.
- Die Paarkorrelationen der Slater-Gegenprobe habe ich mit `code/pd_wick.py` selbst ausgewertet; Energien und Protokolle stammen aus den
  Ausgabedateien und Job-Skripten unter `data/nqs/slater/`. Eigene Rechnung nur der 4×4-Stromtest (`notes/abb/review/calc/cur44_run.sh`).

---

## 8. Literatur

Von mir in dieser Nacht gelesen (Volltext per pdftotext oder Abstract), soweit nicht anders vermerkt:

- H. Xu, C.-M. Chung, M. Qin, U. Schollwöck, S. R. White, S. Zhang, *Coexistence of superconductivity with partially filled stripes in the Hubbard model*,
  Science 384, eadh7691 (2024), arXiv:2303.08376 (Volltext; Paarordnung pro Bindung, SM Gl. 9; Limeswerte SM Abschnitt B.2).
- R. Rende, L. L. Viteritti, A. Georges, *Superconductivity in the t-t′ Hubbard Model from Symmetry-Preserving Neural-Network Quantum States*,
  arXiv:2608.12465 (2026) (Volltext; Tab. I, Abb. 4, Methods).
- L. L. Viteritti, R. Rende, C. Roth, A. Sengupta, G. Carleo, A. Georges, *Beyond Variational Bias: Resolving Intertwined Orders in the Hubbard Model*,
  arXiv:2604.21978 (2026) (Volltext, Tab. I und Abschnitt III).
- A. Chen, R. Chi, J. Gray, S.-J. Du, G. K.-L. Chan, *Extreme competition between stripes and superconductivity in the hole-doped Hubbard model*,
  arXiv:2610.30321v3 (2026) (Volltext, Abschnitte IV–V).
- C. Roth, A. Chen, A. Sengupta, A. Georges, *Superconductivity in the two-dimensional Hubbard model revealed by neural quantum states*,
  arXiv:2511.07566 (2025) (Abstract).
- X. Liang, *Probing d-wave pairing in the t-t′-U Hubbard model with tensor-backflow wave functions*, arXiv:2609.22618 (2026) (Abstract).
- Y. Gu et al., *Solving the Hubbard model with Neural Quantum States*, arXiv:2507.02644 (2025) (Abstract).
- M. T. Schmid, J.-B. Morée, R. Kaneko, Y. Yamaji, M. Imada, *Superconductivity studied by solving ab initio low-energy effective Hamiltonians for carrier
  doped CaCuO₂, Bi₂Sr₂CuO₆, Bi₂Sr₂CaCu₂O₈, and HgBa₂CuO₄*, Phys. Rev. X 13, 041036 (2023), arXiv:2303.06672 (Volltext; Tab. I, Gl. 4–8,
  Abschnitt III B, Anhang E).
- T. Ohgoe, M. Hirayama, T. Misawa, K. Ido, Y. Yamaji, M. Imada, *Ab initio study of superconductivity and inhomogeneity in a Hg-based cuprate
  superconductor*, Phys. Rev. B 101, 045124 (2020), arXiv:1902.00122 (Abstract, Tab. I, Text zu Abb. 4, Anhang C).
- E. van Heumen, R. Lortz, A. B. Kuzmenko, F. Carbone, D. van der Marel, X. Zhao, G. Yu, Y. Cho, N. Barišić, M. Greven, C. C. Homes, S. V. Dordevic,
  *Optical and thermodynamic properties of the high-temperature superconductor HgBa₂CuO₄₊δ*, Phys. Rev. B 75, 054522 (2007),
  arXiv:cond-mat/0610538 (Zahlen über ar5iv gelesen).
- J.-B. Morée, M. Hirayama, M. T. Schmid, Y. Yamaji, M. Imada, Phys. Rev. B 106, 235150 (2022), arXiv:2206.01510 (nur Suchergebnis).
- J.-B. Morée, Y. Yamaji, M. Imada, Phys. Rev. Research 6, 023163 (2024), arXiv:2312.16402 (nur Suchergebnis).
- M. Hirayama, Y. Yamaji, T. Misawa, M. Imada, Phys. Rev. B 98, 134501 (2018) (im Projekt gelesen).
- D. Wu et al., *Variational benchmarks for quantum many-body problems*, Science 386, 296 (2024), arXiv:2302.04919 (V-Score-Definition, Gl. 1, S20–S22).
- M. Schüler, M. Rösner, T. O. Wehling, A. I. Lichtenstein, M. I. Katsnelson, *Optimal Hubbard models for materials with nonlocal Coulomb interactions:
  graphene, silicene, and benzene*, Phys. Rev. Lett. 111, 036601 (2013), arXiv:1302.1437 (Abstract).
- C. Panagopoulos, T. Xiang, W. Anukool, J. R. Cooper, Y. S. Wang, C. W. Chu, *Superfluid response in monolayer high-Tc cuprates*,
  Phys. Rev. B 67, 220502 (2003), arXiv:cond-mat/0304043 (Abstract).
- J. Hofer et al., *Torque magnetometry on single-crystal high temperature superconductors near the critical temperature: a scaling approach*,
  Phys. Rev. B 62, 631 (2000), arXiv:cond-mat/9912052 (Abstract).
- S. Eley, R. Willa, M. K. Chan, E. D. Bauer, L. Civale, *Vortex phases and glassy dynamics in the highly anisotropic superconductor HgBa₂CuO₄₊δ*,
  Sci. Rep. 10, 10239 (2020) (Text zur Anisotropie gelesen: $\gamma\approx32$; Drehmoment-Literatur 27–30).
- S. Wang et al., *The strain derivatives of $T_c$ in HgBa₂CuO₄₊δ: CuO₂ plane alone is not enough*, arXiv:1310.0148 (Abstract).
- M. Izquierdo et al., *Charge order and suppression of superconductivity in HgBa₂CuO₄ at high pressures*, arXiv:1510.03750 (Abstract).
- I. Božović, X. He, J. Wu, A. T. Bollinger, Nature 536, 309 (2016) (nur Zusammenfassungen im Suchergebnis).
- O. Simard et al., *Superfluid stiffness in cuprates: Effect of Mott transition and phase competition*, Phys. Rev. B 100, 094506 (2019) (Abstract; berechnet
  die c-Achsen-Steifigkeit, daher hier nicht als Vergleich verwendet).

Aus dem Gedächtnis, nicht nachgeprüft [G]:

- Y. J. Uemura et al., Phys. Rev. Lett. 62, 2317 (1989); V. J. Emery, S. A. Kivelson, Nature 374, 434 (1995).
- D. J. Scalapino, S. R. White, S. Zhang, Phys. Rev. B 47, 7995 (1993).
- C. C. Homes et al., Nature 430, 539 (2004).
- S. Hikami, T. Tsuneto, Prog. Theor. Phys. 63, 387 (1980).
- C. N. Yang, Rev. Mod. Phys. 34, 694 (1962).
- E. Pavarini et al., Phys. Rev. Lett. 87, 047003 (2001); H. Sakakibara et al., Phys. Rev. Lett. 105, 057003 (2010).
- C. Weber, C. Yee, K. Haule, G. Kotliar, EPL 100, 37001 (2012); N. Kowalski et al., PNAS 118, e2106476118 (2021);
  D. Rybicki et al., Nat. Commun. 7, 11413 (2016).
- J. R. Moreno, G. Carleo, A. Georges, J. Stokes, PNAS 119, e2122059119 (2022) (auch in Rende et al. zitiert).
- B.-X. Zheng et al., Science 358, 1155 (2017); M. Qin et al., Phys. Rev. X 10, 031016 (2020); J. P. F. LeBlanc et al., Phys. Rev. X 5, 041041 (2015)
  (alle auch in Rende et al. zitiert).
- E. Gull, A. J. Millis, Phys. Rev. B 86, 241106 (2012) (in Chen et al. zitiert).
- H.-C. Jiang, T. P. Devereaux, S. A. Kivelson, npj Quantum Materials (2026), arXiv:2511.18644 (nur aus dem Zitat in Rende et al.).
- C. Lin, F. H. Zong, D. M. Ceperley, Phys. Rev. E 64, 016702 (2001) (Twist-Mittelung).
- E. Berg, M. A. Metlitski, S. Sachdev, Science 338, 1606 (2012); Y. Schattner, M. H. Gerlach, S. Trebst, E. Berg, Phys. Rev. Lett. 117, 097002 (2016).
- S. Sorella, Phys. Rev. B 107, 115133 (2023) (VAFQMC; nur über das Zitat in Chen et al.).
