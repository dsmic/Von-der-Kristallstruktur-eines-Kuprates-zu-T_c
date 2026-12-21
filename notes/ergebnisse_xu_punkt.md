# Xu-Punkt mit VAFQMC: Ergebnisse 20./21.12.2026

$U=8$, $t'=-0.2$, $t''=0$, Lochdotierung 1/8. Referenz: Xu et al., Science 2024, $\Delta_d=0.017(3)$ im thermodynamischen Limes
(Plateau $4\Delta_d^2\approx0.0012$), Supraleitung zusammen mit teilgefüllten Streifen. Methode: [tutorial_vafqmc.md](tutorial_vafqmc.md);
Größen und Fallstricke: [tutorial_schaleneffekt.md](tutorial_schaleneffekt.md). Alle Werte variationell (obere Schranken der Energie).

**Produktionsstand:** Alle VAFQMC-Rechnungen bis 21.12.2026 (Roth geschlossene Schale, Xu-Punkt 12×12/16×8, Streifen, transversaler Test) liefen mit dem Code von Commit `490668c` (Archiv-Historie, s. `betrieb.md`; Git-Tag `vafqmc-produktion-2026-12`; Code in `code/` identisch mit `275b45d`). Danach nur Kommentare/Hilfetexte (`b9bd64e`, `4a69186`) und eine Abbruchmeldung für `--nambu --apbcy`; Rechenweg unverändert.

## 1. Energien und Paarkorrelation

| Zustand | 12×12 $E/N$ | $P_d^\mathrm{vert}$-Plateau | 16×8 $E/N$ | $P_d^\mathrm{vert}$-Plateau |
|---|---|---|---|---|
| homogen normal (Mittel 10 Twists) | −0.7359 | 0.00005 | −0.7343 | 0.00013 |
| homogen BCS, projiziert (Mittel 10 Twists) | **−0.7425** | **0.00307(6)** | −0.7368 | 0.00118(12) |
| Streifen ohne Paarung | −0.7405 (Twist (0, 0.13)) | ~0.0006 | **−0.7469** (APBC-y, halbgefüllt) | ~0.0001 |
| Streifen plus Paarung | −0.7416 (Twist (0, 0.13)) | **~0.0013** | −0.7467 | ~0.0002 |

- 12×12: Paarung senkt die Energie gegenüber homogen normal an allen 10 Twists, $\Delta E/N=-0.0066(8)$. Streifen plus Paarung liegt
  innerhalb ~0.001 gleichauf; sein Plateau entspricht $\Delta_d\approx0.018$ (Xu: 0.017(3)), aus einem Twist.
- 16×8: Der halbgefüllte Streifen ohne Paarung ist Grundzustand (0.010 unter homogen BCS); Paarung darauf bringt nichts.
- Kanonischer Normalzustand 12×12 PBC $E/N=-0.734465(80)$ gegen Rendes Pfaffian-NQS $-0.74425$: VAFQMC (4 Schichten, $\tau=0.5$)
  liegt 1.3 % höher.

## 2. Steifigkeiten

Lokal ($d\langle J\rangle/dA$ am festen Zustand, Drude-artig, obere Schranke für $D_s$); x quer, y entlang der Streifen:

| Zustand | 12×12 $\rho_x$ / $\rho_y$ | 16×8 $\rho_x$ / $\rho_y$ |
|---|---|---|
| homogen normal | 0.072 / 0.072 | 0.070 / 0.069 |
| homogen BCS (Twist-Mittel) | 0.058 / 0.058 | 0.065 / 0.063 |
| Streifen ohne Paarung | 0.013 / 0.021 | −0.003 / 0.026 |
| Streifen plus Paarung | 0.018 / 0.024 | – |

Transversal ($\rho_T$ bei $q=2\pi/12$, 12×12, Mittel über 10 Twists; superfluider Anteil, Meißner-Antwort):

| Zustand | $\rho_{T,x}$ | $\rho_{T,y}$ |
|---|---|---|
| homogen BCS | **+0.0153(20)** | **+0.0139(23)** |
| homogen normal | −0.0033(9) | −0.0031(7) |
| freies Gas | −0.006 | −0.003 |

- Gepaart: an 10 von 10 Twists positiv, im Mittel +0.0146(18). Ungepaart: wie das freie Gas (metallisch). Damit ist auf 12×12
  superfluides Gewicht sichtbar, das an der Paarung hängt: etwa 25 % der lokalen Steifigkeit, teils wegen der Dämpfung bei
  $q=2\pi/12$ ($\xi > L/2\pi$).
- Streifen drücken die lokale Steifigkeit auf 0.01–0.025; Paarung auf dem Streifen hebt sie etwas an.

## 3. Einordnung für die $T_c$-Kette

- Experiment Hg1201: nahe 1/8 ($T_c=74$ K) $J\approx0.036\,t$, optimal ($p\approx0.16$, 97 K) $J\approx0.046\,t$; die Kette verlangt
  $\rho_s\approx0.016$ (74 K) bzw. 0.021 (97 K).
- Homogen: lokal ~0.06–0.07 (zu groß), transversal 0.015 (untere Abschätzung wegen $q$-Dämpfung). Streifen: lokal 0.01–0.025.
  Der Bereich des Experiments liegt zwischen diesen Werten; welcher Zustand bei Hg-Parametern gewinnt, entscheidet über $\rho_s$.
- Offen: transversale Antwort von Streifen plus Paarung; zweites $q$ bzw. größere Zelle; Hg-Parameter ($t''=0.18$, $p\approx0.16$);
  Größenserie mit kanonischen (vorzeichengünstigen) Normal- und Streifenzuständen.

Daten: `data/nqs/v3060t/run`, `data/nqs/v3090x/run`, `data/nqs/vtrans/run`. Protokoll: [projekt_hg1201.md](projekt_hg1201.md).
