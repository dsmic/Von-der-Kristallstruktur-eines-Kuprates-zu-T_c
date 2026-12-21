# Grenzen des SBP-Ansatzes (Paardeterminante + Transformer-Backflow)

Stand 9.12.2026. Grundlage: 4×4 U=8, Vergleich mit ED (5+5, 6+5, 5+4, 6+6, 7+7), Schalenmodell, Schalencheck der Produktionsgitter.
Daten: `data/ed/ed_ksym.jsonl`, `data/nqs/sym/`, Logbuch `projekt_hg1201.md` (9.12.).
Code: `nqs_sbp.py --symdump/--spinproj`, `nqs_sym_ana.py`, `ed_ksym.py --irrep`, `shell_agp_44.py`, `shell_check.py`.

## 1. Was der Ansatz strukturell ist

- ψ(x) = det[ f(r_i↑, r_j↓ | x) ] (+ eine Zusatzspalte e^{iK·r}(1+v) bei N↑ = N↓+1).
- Ohne Backflow: f = f(r_i − r_j), im k-Raum ψ = (Σ_k g_k c†_{k↑} c†_{−k↓})^{N/2} = projiziertes BCS/AGP.
  - Nur **gepaarte** Konfigurationen (zu jedem besetzten k↑ ist −k↓ besetzt), Amplituden in **Produktform** Π g_k.
  - Gesamtimpuls K = 0 (bzw. K des Zusatzteilchens).
- Backflow (Transformer) macht f konfigurationsabhängig: im Prinzip universell, praktisch nur eine Korrektur um den Startpunkt.
- **Nicht** eingebaut: Spin-Symmetrie (Sampler erhält nur S_z; Einbettung nicht spinsymmetrisch), Punktgruppe.
  Optional: `--spinproj` erzwingt gerade/ungerade Spinparität über ψ(x) ∓ ψ(Fx).

## 2. Befunde 4×4, U=8

| Fall | Schale bei U=0 | ED-Grundzustand | NQS | ΔE | Fidelity |
|---|---|---|---|---|---|
| 5+5 | geschlossen | A1, K=0 | A1 | 0.012 | 0.9989 |
| 5+4, 6+5 (QP) | 1 Teilchen/Loch, K fest | – | – | 0.016–0.022 | – |
| 6+6 | 1↑1↓ in 6-facher Schale | A1 −14.925; B2 −14.884; B1 −14.863 | B2 (Fermi-Saat) | 0.052 zu ED-B2 | 0.93 (zu B2), 0.03 (zu A1) |
| 7+7 | 2↑2↓ in 6-facher Schale | B1 −11.869 | ohne Projektion: ungerader Spin, −11.53 | 0.34 | 0.04 |
| 7+7 | | | d-Saat + `--spinproj`: überwiegend B1, −11.657 | 0.21 | 0.74 |

## 3. Drei getrennte Fehlerquellen

1. **Spin.** Ohne Projektion kann das Training in ungeraden Spin wandern (7+7: F +0.72…+0.94 statt Singulett).
   Abhilfe: `--spinproj` (7+7: Fidelity 0.04 → 0.74). Bei geschlossener Schale (5+5) nicht beobachtet.
2. **Sektorwahl bei Fast-Entartung.** Liegen mehrere Symmetriesektoren dicht (6+6: A1/B2/B1 innerhalb 0.06), kann die
   Optimierung im falschen landen, auch aus symmetrischer Saat. Der Zustand im gewählten Sektor ist dann gut (0.93).
   Abhilfe wäre eine Punktgruppenprojektion (nicht implementiert) oder eine Saat im Zielsektor.
3. **Darstellbarkeit der offenen Schale.** Bei ≥ 2 Paaren in einer teilweise gefüllten entarteten Schale ist der
   Grundzustand multikonfigurationell mit ungepaarten Konfigurationen. Schalenmodell (1. Ordnung U, `shell_agp_44.py`):
   reines Paarprodukt im B1-Sektor höchstens Fidelity 0.50 (= 0.75 gepaartes Gewicht × 2/3 Produktform), A1 0.72.
   Backflow holt einen Teil heraus (NQS 0.74), aber nicht alles. 1 Paar (6+6) ist dagegen exakt darstellbar
   (bei K=0 ist jeder 1↑1↓-Zustand ein Paarzustand).

## 4. Regel

Der Ansatz ist zuverlässig, wenn der U=0-Zustand im betrachteten (K, Spin)-Sektor **eine einzige gepaarte Konfiguration** ist
und **kein konkurrierender Sektor fast entartet** ist:
- geschlossene Schale bei K = 0;
- geschlossene Schale ± ein Quasiteilchen bei festem K (die Schalenzustände haben verschiedene Impulse).

Offene Schalen kosten Genauigkeit (Punkt 3) und machen die Sektorwahl unsicher (Punkt 2).

## 5. Produktion

| Gitter | Füllung | Schale | Lücke zum nächsten Niveau |
|---|---|---|---|
| 16×8 Hg, APBC-y | 54+54 | geschlossen (8-fach voll) | 0.25 |
| 12×6 Hg, PBC | 31+31 | geschlossen | 0.47 |
| 12×6 t′=0 / t′=−0.2 | 31+31 | geschlossen | 0.27 / 0.16 |

- Rechteckgitter: keine C4, weniger Entartung als 4×4.
- Twist: 16×8 x-Twist hat bei U=0 eine Niveaukreuzung bei A ≈ 0.067. Gemessener Strom J/(4NA) = 0.101 konstant über
  A = 0.025–0.075 → adiabatischer Zweig, kein Schalensprung.
- QP ±1 auf 12×6 / 16×8: ein Teilchen/Loch in entarteter Schale, bei festem K eindeutig → im sicheren Bereich.
- **Offen:** Spinparität F der Produktionszustände (fh168_A0, th126_A0c_cy2) messen (`--symdump`); erwartet F = Singulett-Vorzeichen.

## 6. Großes Limit

- Schaleneffekt im Energiefehler ~ U/N (Gesamtenergie); verschwindet, zusätzlich verwischt eine Paarlücke Δ > Niveauabstand die Schalen.
- Auf erreichbaren Gittern nicht vernachlässigbar: grob 0.7·U/N (aus 4×4 7+7) ≈ 0.04 auf 16×8 bei offener Schale,
  vergleichbar mit dem Twist-Signal (ΔE ≈ 0.07 bei A = 0.05). Schätzung, nicht gemessen.
- Das Wegfallen dieses Effekts sagt nichts über andere Fehler des Ansatzes im großen Limit; die sichern nur Benchmarks bei großem N
  (8×8 AFQMC) und die offenen Punkte (t′=0 ohne d-Korrelation, Anisotropie 16×8).
- Mögliche Tests (nicht gestartet): absichtlich offene gegen geschlossene Füllung auf 8×8/12×6 mit Referenz; Punktgruppenprojektion für 6+6 A1.

## 7. Lokalität und Übertragbarkeit (10.–12.12.2026)

Code: `nqs_sbp_loc.py` (`--local R --attnbg --wbg`, `--f0only`), `transfer_loc.py`, `transfer_full.py`. Logbuch `projekt_hg1201.md` 10.–12.12.

**Gelernte Gewichte gegen Abstand (voller Ansatz):** Attention fällt bis r≈3 um ~10× ab, mit gleichem Profil auf 12×6 und 16×8, danach bleibt ein flacher Rest von ~0.05. Die W-Hülle fällt wie exp(−λr) mit λ 0.38 (12×6) bzw. 0.44 (16×8). f0 ist langreichweitig (Paarschwanz).
→ Der Korrelationsteil sieht auf beiden Gittern ähnlich aus. f0 ist weder lokal, noch passt es an eine saubere BCS-Paarfunktion: Ein Teil der Paarung steckt im Backflow.

**Was die Beschränkung auf ein Fenster kostet** (außerhalb des Fensters gilt ein konstanter Untergrund; hart abgeschnitten bricht der Zustand völlig zusammen):

| Gitter | R | E lokal | E voll | Verlust |
|---|---|---|---|---|
| 4×4 | 2 | −17.489 | −17.498 | 0.009 |
| 12×6 | 3 | −57.830 | −58.423 | 0.59 (1 %), stagniert |
| 12×6 | 4 | −58.160 | −58.423 | 0.26, fiel noch (R=4 deckt 42/72 Klassen ab, kaum noch lokal) |

- R3c hat λ = 1.09 gelernt statt 0.38: Das Fenster verzerrt den Korrelationsteil.
- Deutung (nicht bewiesen): Dem lokalen Ansatz fehlen langreichweitige Korrelationen ohne Paarung (AF, Streifen). Die Paarung trägt f0.
- ρ (12×6): lokal R=3 0.1610(28) gegen voll 0.1461(28) → **lokal 10 % höher** (3.7σ). Das passt zur Deutung: Fehlen konkurrierende Fernkorrelationen, wird die Supraflüssigkeit überschätzt. Gegen den Faktor ~2.4 zum Experiment ist der Effekt klein.

**Übertragung auf 16×8** (Referenz fh168_A0 −107.43):

| Zustand | E | varE |
|---|---|---|
| c1: R3c-Netz + fremdes f0 | +58.5 | – |
| c3: direkt übertragen, Untergrund ×44/99 skaliert | −63.6 | 213 |
| f0c3: c3, nur f0 nachtrainiert (80 it) | −100.16 | 67.6 |
| c1r3: auf 16×8 voll nachtrainiert | −102.86 | 25.5 |

Voller Ansatz 12×12 aus 12×6 (`transfer_full.py`): mit übertragenem f0 −72.2, mit f0 als Seed −64.3, zufälliger Start +199. Ziel −109.2.

**Folgerungen:**
- Die direkte Übertragung scheitert vor allem an f0. Der Korrelationsteil überträgt sich nur teilweise: f0c3 hat 2.7× die Varianz von c1r3.
- Größenkonsistent ist der lokale Ansatz nicht: Das Defizit pro Platz beträgt 0.036 t auf 16×8 gegen 0.008 auf 12×6.
- Für die Produktion bleibt der volle Ansatz maßgeblich. In die Fehlerabschätzung von ρ geht ein: Fehlende Fernordnung verschiebt ρ um ~+10 %.
- Offen (12.12., Physik statt Zeitersparnis): Ist f0 als Funktion im k-Raum (g_k gegen ε_k und Form der d-Welle) zwischen den Gittern dieselbe Funktion? Dann wäre eine Übertragung im k-Raum möglich und physikalisch sinnvoll, die Übertragung im Ortsraum dagegen nicht. Im strengen Sinn ineinander geschachtelte Gitter gibt es kaum: L mit Twist θ ⊂ 2L mit 2θ, aber bei gleicher Dichte sind selten beide Schalen geschlossen.
