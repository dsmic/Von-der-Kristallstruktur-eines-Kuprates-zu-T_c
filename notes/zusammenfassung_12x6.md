# Steifigkeit 12×6 und T_c-Abschätzung (Stand 6.12.2026, 21:30)

## Definition und Methode
- Twist-Steifigkeit ρ = [E(A) − E(0)] / (2N A²), N = 72. A ist die Peierls-Phase pro x-Bindung (Elektronenphase; Paarphase 2A). A = 0.10, Gesamtphase 1.2.
- ρ ist genau die Phasensteifigkeit J, die man aus der Eindringtiefe λ_ab erhält.
- E(A) wird jeweils getrennt trainiert (NQS: Paarteil + Transformer-Backflow, --cy = komplexer Backflow). Gemessen wird mit 262144 Samples, die Fehler stammen aus Blocking.
- Diamagnetische Schranke (frozen): ρ ≤ −Σ_b D_b² ⟨h_b⟩ / (4N). Wahre Schranke inklusive t′ und t″: Hg x 0.206(2), t′=0 x 0.141–0.148.

## Ergebnisse 12×6, U=8, 31↑31↓ (n = 0.86)

| Modell | Paar (gleicher Ansatz, gleicher Pfad) | ρ_x | Schranke | Relaxation |
|---|---|---|---|---|
| t′=0 | vorwärts, ohne cy (ältere Serie) | 0.123(4) | 0.149 | 17 % |
| t′=0 | vorwärts, cy, feste lr (tq126_*_cy) | 0.075(4) | 0.147 | 49 % |
| t′=0 | rückwärts, cy, Kaltstart im Twist + decay (rq126_*) | **0.077(4)** | 0.141 | 45 % |
| t′=0 | vorwärts, cy, decay (fq126_*) | **0.081(4)** | 0.147 | 45 % |
| Hg (t′=−0.19, t″=0.18) | vorwärts, cy, feste lr | 0.145(5) | 0.206 | 30 % |
| Hg | vorwärts, cy, decay (th126_*_cy2) | **0.151(4)** | 0.206 | 27 % |
| Hg, y-Richtung | ohne cy, ältere Serie | ~0.125 | ~0.17 | unsicher |

Was diese Werte stützt:
- **4×4 5/5 gegen ED:** 0.142 gegen 0.133, also 5–7 % zu hoch. Die Twist-Zustände sind etwas schlechter trainiert.
- **Mott-Test 4×4 8/8 (Halbfüllung):** NQS −0.017(4), ED −0.019, Schranke 0.117. Der Ansatz schafft mehr als 100 % Relaxation, obwohl seine absolute Energie 3 % neben der ED liegt.
- **Pfadunabhängigkeit 12×6 t′=0:** rückwärts 0.077 gegen vorwärts 0.075. Die absoluten Energien der beiden Trainingslinien unterscheiden sich um bis zu 0.18, ρ bleibt trotzdem gleich.
- **Abklingende Lernrate:** Sie senkt beide Energien um ~0.12, ρ ändert sich nicht (Hg 0.145 → 0.151).

Offen:
- **Tangentialmethode** (lineare Antwort im Parameterraum): Sie erfasst nur 6–7 % der trainierten Relaxation, in beiden Richtungen. Die trainierten Zustände sind nichtlinear verbunden.
- **Einhüllende vieler steifer Täler?** Möglich wäre, dass die gemessene Steifigkeit aus vielen einzeln steifen Tälern zusammengesetzt ist. Klärung durch die volle Tangentialmethode heute Nacht (lrp126r0/rx), eventuell zusätzlich A=0.05.
- **Ist der Grundzustand des Modells überhaupt supraleitend?** Die Twist-Krümmung im endlichen System misst das Drude-Gewicht D, und auch ein Metall hat D ≠ 0. ρ_s = D gilt nur für einen Supraleiter. DMRG auf 12×6 bei t′=0 zeigt exponentiell abfallende Paarkorrelationen und Streifen, der NQS-Torus dagegen keine Streifen. → Unsere Werte sind „D unter Annahme SC“, also obere Schranken für ρ_s.

## T_c
T_c = c · ρ · t / k_B, mit t = 0.461 eV = 5350 K.

- c = 0.9 stammt aus DQMC am attraktiven Hubbard-Modell (s-Welle, KT; c < π/2, weil ρ_s(T) bis T_c abnimmt).
- Bei d-Wellen bauen Knotenquasiteilchen ρ_s(T) linear ab. Daraus folgt c_d ≈ 0.9·(1 − b) mit b ≈ 0.5–0.6 (YBCO, aus dem Gedächtnis), also c_d ≈ 0.4.
- Experimentell gilt für Hg1201 T_c/J ≈ 0.4 (aus dem Gedächtnis), konsistent mit c_d.

| | ρ | T_c (c = 0.9) | T_c (c_d ≈ 0.4) |
|---|---|---|---|
| Hg, 12×6 | 0.151 | 730 K | 320 K |
| t′=0, 12×6 | 0.077 | 370 K | 165 K |
| Experiment Hg1201 (aus dem Gedächtnis) | J ≈ 0.043 t (λ_ab 150–200 nm) | T_c ≈ 97 K | |

Der Vergleich, der nicht von c abhängt: ρ_Hg = 0.151 gegen J_exp ≈ 0.04. **Unser ρ ist 3–4× zu hoch.**

Die erwarteten Größenordnungen der möglichen Ursachen:
1. **Endliche Größe:** 12×6 ist klein und anisotrop, Ly = 6. Wird mit 16×8 geklärt, das bis Mitte der Woche läuft.
2. **D ≠ ρ_s:** Ist das Modell nicht oder nur schwach supraleitend (Streifen), misst der Twist metallisches D. Das ist ein Prinzipproblem des Verfahrens. Abhilfe wäre ein Supraleitungsnachweis, z. B. durch Paarkorrelationen auf 16×8.
3. **Modell:** Einbandmodell, U = 8 fest, ohne Unordnung, Zwischenlagen und Phononen. Das experimentelle λ enthält auch Unordnung.
4. **Methodenfehler:** Die bisherigen Tests (4×4 +5–7 %, Mott, Pfad) sprechen gegen einen großen Methodenfehler bei 12×6. Offen bleibt das Bild der Einhüllenden.

**Fazit:** Für das Modell auf 12×6 ist ρ_x(Hg) ≈ 0.15 robust gemessen. Daraus folgt T_c ≈ 320 K mit d-Wellen-c bzw. 730 K mit s-Wellen-c, statt 97 K. Ein Faktor 3–4 in ρ ist mit endlicher Größe und der Frage D ≠ ρ_s vereinbar. Die Finite-Size-Frage entscheidet 16×8.
