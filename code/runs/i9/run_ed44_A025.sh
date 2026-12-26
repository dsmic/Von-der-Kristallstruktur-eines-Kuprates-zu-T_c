#!/bin/bash
# 26.12.2026 (i9): exact 4x4, 7+7, U 8, Xu hoppings at theta_x = 0.95, 1.0, 1.05 (A = 0.2375, 0.25, 0.2625): energy and current for the NQS trained at A = 0.25 (runs/v3060f/next4_nqs.sh). Starts after run_dca.sh.
cd "$(dirname "$0")/../../.."; until [ -f data/cdmft/dca/done ]; do sleep 30; done; O=data/ed/hg44
for t in 0.95 1.0 1.05; do OMP_NUM_THREADS=6 ${PY:-python} code/ed_lanczos_tt.py 4 4 7 7 8 -0.2 0 $t 0 > $O/th_xu_$t.json 2> $O/th_xu_$t.log & done; wait; date > $O/th.done
