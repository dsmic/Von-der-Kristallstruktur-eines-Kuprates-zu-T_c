#!/bin/bash
# 26.12.2026 (i9): exact 4x4, 7+7, U 8, Xu hoppings in the sector of total momentum 0 (ed_lanczos_tt.py, START=K0) at theta_x = 0.4 (check: ground state there), 0.9, 1.0, 1.1. At theta = 1.0 (A = 0.25) the ground state
# belongs to another sector (-12.122, level crossing near theta 0.6), a translation-invariant NQS cannot reach it. Starts after run_ed44_A025.sh.
cd "$(dirname "$0")/../../.."; until [ -f data/ed/hg44/th.done ]; do sleep 20; done; O=data/ed/hg44
for t in 0.4 0.9 1.0 1.1; do START=K0 OMP_NUM_THREADS=5 ${PY:-python} code/ed_lanczos_tt.py 4 4 7 7 8 -0.2 0 $t 0 > $O/k0_xu_$t.json 2> $O/k0_xu_$t.log & done; wait; date > $O/k0.done
