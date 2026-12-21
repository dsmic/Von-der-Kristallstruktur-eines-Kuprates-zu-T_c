# VAFQMC Performance-Review (17.12.2026)

Unabhängige Prüfung durch einen Subagenten (Opus, Effort extra high). Auftrag: nur sichere, deutliche Vorteile, keine paar Prozent. Prototypen liegen in `vafqmc/perf/`. Die Originaldateien blieben dabei unverändert. Übernommen wurde das Ergebnis als `vafqmc/vafqmc_fast.py` und als fusionierter Pfad in `vafqmc_par.py`. Mit `VAFQMC_FUSED=0` läuft wieder der Originalpfad.

## Bericht des Subagenten (wörtlich)

**Kurzfassung:** Die eine große Bremse sitzt in `batch_grad` + `O_stats`, nicht im Sweep. Ein fusionierter Gradient ist als Prototyp fertig und gegen das Original geprüft. Auf der CPU ist er gemessen 2,4–3,1× schneller im Gradiententeil; auf der GPU schätze ich ~2–2,5× pro Iteration, gemessen habe ich dort nicht.

**Wohin die Zeit geht** (i9-CPU, 16x8 54+54, f32, QR=2, 64 Chains, pro Batch)
- Sweep 0,98 s (24 %), `batch_grad` 1,21 s (29 %), `O_stats` 1,98 s (47 %). Builder 7 ms, egal.
- Auf der GPU ist der Sweep-Anteil wohl kleiner: in deinen 1070-Ti-Logs (s86_hom) sind es 0,17 s pro Sweep bei 5,3 s/it, also ~13 %.

**Gefundene Redundanz** (alles nachgemessen, nicht nur angenommen)
1. **`O_stats` geht pro Sample rückwärts durch `expm(-T)` und den f64-`eigh` des Builders.** Unter `vmap` werden alle drei Padé-Zweige und alle 16 Squarings ausgeführt, weil die Prädikate über die 10 Matrizen gebatcht sind. Das passiert für bra und ket getrennt.
   - Gemessen: ~0,84 ms pro 128×128-VJP, rund die Hälfte von `O_stats`.
   - Geschätzt: ~2,2 G MAC pro Sample, gegenüber ~35 M MAC für einen ganzen E_L-Vorwärtslauf.
   - Daher kommt auch die Speicherspitze: 5,1 GB temp bei Chunk 256 (CPU-Bufferanalyse). Das passt zu deinem 4,7-GB-OOM auf der 1070 Ti.
2. **`batch_grad` macht 4 Vorwärtsläufe** (`lws`, `parts`, jacrev-Primal, checkpoint-Remat) **und 3 Backward-Pässe** (jacrev über A, B, C). Dazu kommt 1 Vorwärts- und 1 Backward-Lauf in `O_stats`. Dabei folgen gB = Σ Re(s_i) O_i und gC = Σ O_i direkt aus den O_i.

**Rangliste**

**1. Fusionierter Gradient + SR-Statistik** (einziger klarer Gewinn)
- **Was er macht:**
  - Einmal pro Iteration: E = expm(-T), phi, a und J = d(dense)/dθ per `jacfwd` berechnen (P Spalten).
  - Pro Sample: 1 Vorwärtslauf und 2 Backward-Pässe bis zu den dense-Parametern.
  - Daraus: O_i = Jᵀg, gA = Jᵀ Σ∇Re(E_L s) + Σ Re(E_L s) O_i, gB, gC, Osum, OO.
- **Faktor, gemessen (CPU):**
  - Gradiententeil 16x8: 2,45× bei 64 Chains (3,19 s → 1,30 s), 2,4–3,1× bei 32 Chains.
  - Mit Twist (komplex, 8x6): 5,2×.
  - Pro Iteration inkl. Sweep: 1,8× bei 16x8. End-to-end mit dem Treiber auf 8x6: 1,0 → 0,5 s/it.
- **Faktor, geschätzt (GPU):** ~2–2,5× pro Iteration, weil der Sweep dort nur ~10–15 % ausmacht. Das hieße 3090 12,6 → ~5–6 s, 1070 Ti 43 → ~18–20 s, 16x16 ~100 → ~40–50 s.
- **Speicher:** temp 5,1 → 1,35 GB bei Chunk 256 auf 16x8 (bei 32 Chains: 641 → 169 MB). Damit passt Chunk 256 auf die 1070 Ti, und 16x16 mit Chunk 256 ist auf der 3090 unkritisch. Beim Original wären das grob 20 GB.
- **Korrektheit, gleiche Konfigurationen:**
  - E stimmt auf 2e-7 relativ, gA/gB/gC/Osum/OO auf ≤ 7e-6, S auf 2e-6.
  - E_L ist bitidentisch, die Vorzeichen sind identisch.
- **Gegen eine f64-Referenz ist der Prototyp genauer:**
  - Gradientenfehler 5–7e-6 statt 5e-5…3e-4, SR-Schritt 1–2e-5 statt 6e-5…2e-4.
  - Grund: rw ist exakt 1. Im Original ist rw = exp(lw − lws) aus zwei getrennt gerundeten f32-Vorwärtsläufen.
- **Treiber end-to-end, gleicher Seed:** E und θ sind die ersten 3 Iterationen identisch. Danach laufen die Markov-Ketten wegen Unterschieden auf f32-Niveau auseinander, das ist zu erwarten. `VAFQMC_FUSED=0` reproduziert das Original exakt.
- **Risiko:** gering. Der Pfad ist nur aktiv bei npar ≤ 128, nicht bei nambu/adam/phifree; sonst greift automatisch der Originalpfad. Der Twist-Pfad ist getestet.

**Nicht gefunden (≥ 1,5×, sicher):** Der Sweep bleibt danach mit ~25–30 % auf der GPU der Boden. Die Sherman-Morrison-Schleife über die Sites ist speichergebunden, und Delayed Updates senken bei n_e/N ≈ 0,4 den Traffic nicht. Ob CholQR (batched trsm/potrf) auf der GPU teuer ist, zeigt nur ein Profil mit `jax.profiler`.

**Randnotiz:** Auf der 3090 (Ampere) laufen f32-Matmuls mit DEFAULT-Precision als TF32, solange `JAX_DEFAULT_MATMUL_PRECISION=highest` nicht gesetzt ist. Die Kontraktion im Prototyp nutzt explizit HIGHEST.

**Fazit:** Nach dem fusionierten Gradienten ist außer dem Sweep nichts Großes mehr übrig.

Prototypen in `vafqmc/perf/`:
- `fast.py` – die fusionierten Funktionen
- `vafqmc_par_fast.py` – Drop-in-Treiber; nur die Gradientenschleife ist geändert, `VAFQMC_FUSED=0` gibt das Original
- `compare.py`, `accuracy.py`, `breakdown.py`, `bench_orig.py`, `common.py` – Benchmark und Validierung

## Was danach gemessen und entschieden wurde

| Prüfung | Ergebnis |
|---|---|
| GPU 1070 Ti, 16×8, A = 0, 2048 Ketten, chunk 64 (`perf/compare.py`) | pro Batch 5.3×, **pro Iteration 3.17×** (42.8 → 13.5 s); Gradient max. rel. Abweichung 3.5e-5, S 8e-8, E_L bitgleich, Vorzeichen identisch |
| GPU 1070 Ti, 16×8, Twist A = 0.05 | pro Iteration 2.79× (22.4 → 8.0 s); Gradient 3.7e-6 |
| 3090, 16×8, komplexer Twist, Produktionsläufe | alt 27.8 s/it (v168xa_hom), fusioniert ~11.9 s/it (v168ya_hom) → 2.3× |
| 3080 (210 W), 16×16, Streifen, Produktion | 24.8 s/it (geschätzt vorher ohne Fusion ~105 s/it auf einer 3090) |
| Randnotiz TF32 | eigener Test: TF32 1.4× schneller bei 256er-Matrizen, aber E_L-Fehler 6e-3 (Median) statt 1e-5 → nicht verwendet; vast-Instanzen setzen `JAX_DEFAULT_MATMUL_PRECISION=highest` über env.sh |

Übernommen am 17.12. als Standardpfad (`vafqmc/vafqmc_fast.py`, `vafqmc_par.py`, Kopien in `code/`).

## 18.12. Kernel profile on the box (JAX profiler / CUPTI activity, 15 s window mid-training, 16x16 Hg 107+107, 512 chains, f32)
- GPU busy 99 %, 486k kernels (32k/s, avg 31 us) -> not launch-bound.
- Top 3 = Ising site update in the sweep (vafqmc_ising.py, site()): loop_select_fusion_10 20 % (463 us: O^-1 rank-1 update + where(acc)),
  2x input_reduce_fusion 21 % (114-127 us: u = O^-1 G[:,i], v = B[i] O^-1). O^-1 = 107x107 x 512 chains x 2 spins = 47 MB:
  update 94 MB / 463 us = 203 GB/s = measured stream bandwidth of the 1070 Ti (202 GB/s); matvecs ~185 GB/s -> purely bandwidth-bound,
  O^-1 passes through memory 3x per proposed flip. GEMM/TRSM/GETRF (gradient, propagation) ~20 %.
- Consistent with 3060 vs 1070 Ti: FP32 ~1.0x, bandwidth 1.65x, VAFQMC 1.46-1.5x.
- Possible optimisation (not implemented): delayed updates (accumulate k accepted flips as low rank, u/v with O(mk) corrections,
  O^-1 rewrite every k flips by GEMM) -> removes most of the update pass; estimate sweep ~1.5-2x, total ~1.3x.

## 18.12. L2-cache test: sweep time per chain vs chain count (bench_chains.py, 16x16 Hg 107+107, f32, QR2; O^-1 = 92 KB/chain)
| chains | O^-1 set | RTX 5070 (48 MB L2, 571 GB/s, 175 W) | RTX 3060 (3 MB L2, 333 GB/s, 130 W) |
|---|---|---|---|
| 64 | 6 MB | 2.22 ms | 5.87 ms |
| 128 | 12 MB | 1.36 | 4.02 |
| 256 | 23 MB | 1.29 | 3.77 |
| 512 | 47 MB | **1.25** | 3.50 |
| 768 | 70 MB | 1.66 | 3.66 |
| 1024 | 94 MB | 1.68 | 3.46 |
| 2048 | 188 MB | OOM (12 GB; sweep wants 5.4 GB extra) | OOM |
- Cache effect exists but is small: 1.3x when the O^-1 set fits L2 (step between 47 and 70 MB on the 5070; none on the 3060).
  Traffic ~750 MB per chain-sweep -> effective 600 GB/s in L2, 450 GB/s from DRAM (5070), 215 GB/s (3060): even L2-resident the
  loop kernels barely exceed DRAM bandwidth (loop/launch structure, small kernels) -> no multi-TB/s.
- 5070 / 3060 per chain-sweep: 2.1x (DRAM regime), 2.8x (512 chains, L2). Use <= 512 chains (+ larger nsub) on cards with big L2.

## 18.12. --chunk for the gradient part (16x16 Hg, 512 chains x 4, s/it from it 10..20)
| chunk | RTX 5070 | RTX 3060 |
|---|---|---|
| 16 | 7.40 | 13.70 |
| 32 | 5.10 | 13.00 |
| 64 | **5.00** | **12.50** |
-> chunk 64: 1.48x on the 5070, 1.10x on the 3060; full iteration 5070/3060 = 2.5x (price 12 vs 5 cent = 2.4x -> equal per work, 5070 twice as fast). Use chunk 64 on 12 GB cards.
