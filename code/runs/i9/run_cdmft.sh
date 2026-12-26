#!/bin/bash
# 25.12.2026 (i9): cluster DMFT, 2x2 plaquette, 16 bath spin orbitals (cdmft.py), U 8. Comparison with Wang et al. (arXiv:2611.39040, D_s / 4): t' 0, t'' 0: 0.037(2) at doping 0.125, ~0.053 at 0.16;
# t' -0.3, t'' 0.2: 0.055(2), ~0.056. Then the Xu point (t' -0.2, t'' 0; VAFQMC 12x12 0.057(2)) and the Hg hoppings (t' -0.19, t'' 0.18). Two jobs in parallel.
cd "$(dirname "$0")/../.."; O=../data/cdmft; export NUMBA_NUM_THREADS=12 OMP_NUM_THREADS=12 OPENBLAS_NUM_THREADS=12
r() { [ -f $O/$5.json ] || taskset -c $(($1 * 12))-$(($1 * 12 + 11)) nice ${PY:-python} cdmft.py $2 $3 $4 $O/$5.json 8 $6 > $O/$5.out 2>&1; echo "$5 $(date +%d.%H:%M) $(tail -1 $O/$5.out)" >> $O/cdmft.log; }
( r 0 -0.3 0.2 0.125 wb_125; r 0 -0.19 0.18 0.125 hg_125 $O/wb_125.json; r 0 -0.19 0.18 0.16 hg_160 $O/hg_125.json; r 0 -0.3 0.2 0.16 wb_160 $O/wb_125.json ) &
( r 1 0 0 0.125 wa_125; r 1 -0.2 0 0.125 xu_125 $O/wa_125.json; r 1 0 0 0.16 wa_160 $O/wa_125.json; r 1 -0.2 0 0.16 xu_160 $O/xu_125.json ) & wait; date >> $O/cdmft.done
