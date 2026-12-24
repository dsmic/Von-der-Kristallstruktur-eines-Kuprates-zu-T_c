# BCS-VAFQMC auf 12×6 Hg: Energie gegen eingeprägte d-Wellen-Paarung Δ₀

Stand 19.12.2026. Daten: `data/nqs/box1219/` (`nbs_d*.out/json/pkl`, `nb126.*`).

**Nachtrag:** Mit fester Teilchenzahl (projiziert, 60 Elektronen) ist schwache Paarung energetisch neutral: −61.918(67), −61.916(56), −61.884(99), −61.397(134) für $\Delta_0=0$, 0.05, 0.1, 0.2. Der Nachteil bei kleinem $\Delta_0$ in den Tabellen unten stammt also von der schwankenden Teilchenzahl.

## Frage

Will das Hg-Modell auf 12×6 eine d-Wellen-Paarung? Sowohl unser VAFQMC-Zustand ohne Paarung als auch NQS ergeben ρ ≈ 0.11–0.12. Der transversale Test und die Paarkorrelationen zeigen dagegen ein Metall: ρ_T/D ist gleich dem Wert des freien Gases, und P_d liegt unter dem freien Gas. Um das zu prüfen, braucht man einen Ansatz, der Paarung darstellen kann.

## Aufbau

- **Modell:** 12×6, APBC-x, U = 8, t′ = −0.19, t″ = 0.18, Ziel ⟨N⟩ = 60 (n = 0.833). Auf den d-Knoten liegen keine k-Punkte, die BdG-Lücke bleibt also offen.
- **Ansatz:** Sorellas VAFQMC mit BCS-Startzustand (Nambu, großkanonisch), τ = 0.5, n = 4. 16 Parameter: H_MF mit t, t′, t″, D_AF, μ und d-Feld Δ; BCS-Zustand mit t′₀, t″₀, D_AF0, μ₀ und Δ₀; dazu 4 Zeitschritte und c.
- **Protokoll:** Δ₀ wird festgehalten (`--freeze alpha0:4`). Alles andere wird optimiert, auch das d-Feld im Propagator. Das physikalische μ wird pro Iteration auf ⟨N⟩ = 60 geregelt. Testformat: 512 Ketten × 4, 150 Iterationen, Mittel über die letzten 30, Auswertung mit 163 840 Samples. Schutz mit `--phi_gap 0.03` und `--phi_occ`.
- **Validierung:**
  - Nambu-Schätzer mit Δ ≠ 0 im Fock-Raum exakt (2×2, 3×2; E_L, N_L, Gewichte auf 10⁻¹⁴).
  - Fusionierter Gradient identisch mit dem Originalpfad.
  - Bei Δ₀ = 0 ist der Zustand exakt kanonisch.

## Ergebnisse

| Δ₀ (fest) | ⟨H⟩ | ⟨N⟩ | μ am Ende | **E bei N = 60** | gegen Δ₀ = 0 | ⟨s⟩ | d-Feld im Propagator |
|---|---|---|---|---|---|---|---|
| 0 | −62.012(36) | 60.000 | 1.60 | **−62.012(36)** | – | 0.65 | 0 |
| 0.05 | −61.626(49) | 60.018 | 1.42 | **−61.652(49)** | +0.36 | 0.56 | −0.042 |
| 0.1 | −61.851(43) | 59.762 | 1.19 | **−61.569(43)** | +0.44 | 0.49 | −0.053 |
| 0.2 | −61.116(59) | 59.921 | 1.35 | **−61.010(59)** | +1.00 | 0.41 | −0.076 |

E bei N = 60 ist korrigiert als ⟨H⟩ − μ(⟨N⟩ − 60).

Zum Vergleich:

| Zustand | E |
|---|---|
| VAFQMC kanonisch, Produktionsformat (2048 × 4, 300 it) | −62.077(23) |
| erster freier BCS-Lauf (nb126; Δ₀ von 0.1 → 0.02 gefallen, Sprung bei it 135) | −61.891(45) bei ⟨N⟩ = 60.05 |
| NQS | −61.604(8) |

## Strafe durch die großkanonische Schwankung

Ein Zustand mit schwankender Teilchenzahl liegt bei festem ⟨N⟩ wegen der Konvexität von E(N) über E(⟨N⟩). Die Strafe beträgt etwa ½·(dμ/dN)·Var(N).

| Δ₀ | Var(N) des BCS-Zustands (exakt aus φ) | Strafe bei dμ/dN = 0.04–0.08 | Energienachteil |
|---|---|---|---|
| 0.05 | 9.4 | 0.19–0.38 | +0.36 |
| 0.1 | 8.1 | 0.16–0.32 | +0.44 |
| 0.2 | 10.0 | 0.20–0.40 | +1.00 |

## Einordnung

1. Mit jedem Δ₀ > 0 liegt ⟨H⟩ bei N = 60 **höher** als ohne Paarung, und das Vorzeichen wird schlechter.
2. Für **Δ₀ ≤ 0.1 ist die Strafe so groß wie der gesamte Energienachteil.** Ohne Schwankung der Teilchenzahl wäre eine schwache Paarung also möglicherweise neutral oder leicht günstig. Die großkanonische Rechnung kann das nicht entscheiden.
3. **Δ₀ = 0.2 kostet deutlich mehr als die Strafe.** Starke Paarung ist für dieses Modell klar ungünstig.
4. Begleitend in allen Läufen mit Paarung: Das d-Feld im Propagator wächst mit Δ₀, und t′₀ im BCS-Zustand driftet ins Positive. Der Ansatz kompensiert die eingeprägte Paarung offenbar über andere Parameter.

## Vorbehalte

- Var(N) gilt für den unpropagierten BCS-Zustand. dμ/dN ist nur abgeschätzt (Faktor 2).
- Testformat mit 150 Iterationen, nicht voll konvergiert. Δ₀ = 0 liegt 0.065(43) über dem kanonischen Produktionswert.
- 12×6 ist klein. Die Schalenstruktur, Lücke 0.36, begünstigt den Zustand ohne Paarung zusätzlich.

## Nächster Schritt (beschlossen): Weg 2, Projektion auf feste Teilchenzahl

- P_N = (1/N_q) Σ_q e^{iφ_q(N̂ − 60)} wirkt im Nambu-Raum als Einteilchen-Diagonalmatrix mit den Phasen e^{±iφ_q}. Pro Sample sind das N_q ≈ 12–16 Determinanten. H vertauscht mit P_N.
- Sampling vorerst mit unprojiziertem Gewicht plus Umgewichtung. Dafür braucht der fusionierte Gradient und die SR-Matrix Umgewichtungsfaktoren.
- Validierung exakt im Fock-Raum (Infrastruktur aus `test_nambu_exact.py`).
- Dann dieselbe Δ₀-Reihe projiziert. Liegt dort ein Δ₀ > 0 unter −62.01, will das Modell Paarung. Dann folgen `--rho_q` und P_d auf diesem Zustand.
