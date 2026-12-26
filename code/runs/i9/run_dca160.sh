#!/bin/bash
# 26.12.2026 (i9): DCA on 2x2 with 16 bath orbitals and the bath fit of Wang et al. at doping 0.16 (optimally doped Hg1201: measured 0.046), started from the results at 0.125. Appends to data/cdmft/dca/dca.log.
cd "$(dirname "$0")/../.."; O=../data/cdmft/dca; PY=${PY:-python}; export NBK=2 ITER=50 TOL=1e-4 MIX=.7 ANDERSON=4 BETA=314.159 WP=0 WC=7.5
for s in "hg -0.19 0.18" "xu -0.2 0" "wa 0 0" "wb -0.3 0.2"; do set -- $s; N=$1_160_wang; [ -f $O/$N.json ] || $PY cdmft_dca.py $2 $3 0.16 $O/$N.json 8 $O/$1_wang.json > $O/$N.out 2>&1; echo "$N: $(grep -c ^it $O/$N.out) iterations | $(grep ^it $O/$N.out | tail -1 | cut -c1-140) | $(tail -1 $O/$N.out)" >> $O/dca.log; done
