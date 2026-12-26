#!/bin/bash
# 25./26.12.2026 (i9): cluster DMFT with 24 bath spin orbitals (cdmft_k.py, 1.5e8 states, bath size of Wang et al.), each run started from the converged result with 16 (run_cdmft.sh); order: Wang's two
# parameter sets at doping 0.125, then the Hg hoppings and the Xu point. About 1000 products H v of 1.5-2.5 s per iteration.
cd "$(dirname "$0")/../.."; O=../data/cdmft
r() { until [ -f $O/$4.json ]; do sleep 30; done; [ -f $O/$4_b24.json ] || nice -n 5 ${PY:-python} cdmft_k.py $1 $2 $3 $O/$4_b24.json 8 $O/$4.json > $O/$4_b24.out 2>&1; echo "$4_b24 $(date +%d.%H:%M) $(tail -1 $O/$4_b24.out)" >> $O/cdmft.log; }
r -0.3 0.2 0.125 wb_125; r 0 0 0.125 wa_125; r -0.19 0.18 0.125 hg_125; r -0.2 0 0.125 xu_125; date >> $O/cdmft24.done
