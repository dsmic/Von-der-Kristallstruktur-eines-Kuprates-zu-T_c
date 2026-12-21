# VAFQMC für das 2D-Hubbard-Modell (eigener JAX-Code)

Angelegt 16.12.2026. Ziel: das Verfahren hinter dem besten varbench-Eintrag (16×16, U = 8, n = 7/8: −0.7587, Sorella) selbst
nachvollziehen; Vergleich mit unserem NQS (−0.7503).

- Methode: Sorella, arXiv:2101.07045; Struktur (HMC über kontinuierliche HS-Felder, Reweighting-Gradient) nach hafqmc
  (Chen, Zhang, E, Car, github.com/y1xiaoc/hafqmc, Apache-2.0). Gitter-/Hubbard-Teil eigen.
- Umgebung: conda env NetKet (nur JAX/optax, NetKet selbst wird nicht benutzt).
- `vafqmc.py Lx Ly Nup Ndn U tag [--L Schichten --tau Projektionszeit --chains --iters --lr --neval]`

Prüfstufen: (1) U = 0 exakt (−24.000 auf 4×4 5+5: ok); (2) 4×4 5+5 gegen ED (U = 4, U = 8: −17.510); (3) 8×8 gegen Levy/Morales/Zhang
(PRR 6, 013237); (4) 16×16 gegen varbench.


**Ab 21.12.2026:** Anwendung, Ansätze und Arbeitsablauf stehen in `tutorial_vafqmc.md`.

**Produktionsstand:** Alle VAFQMC-Rechnungen bis 21.12.2026 (Roth geschlossene Schale, Xu-Punkt 12×12/16×8, Streifen, transversaler Test) liefen mit dem Code von Commit `490668c` (Archiv-Historie, s. `betrieb.md`; Git-Tag `vafqmc-produktion-2026-12`; Code in `code/` identisch mit `275b45d`). Danach nur Kommentare/Hilfetexte (`b9bd64e`, `4a69186`) und eine Abbruchmeldung für `--nambu --apbcy`; Rechenweg unverändert.
