#!/bin/bash
# 26.12.2026 (i9): cellular DMFT with 16 bath orbitals and the bath fit of Wang et al. (equal weights, beta 100 pi, frequencies up to 7.5 t) at both dopings; results data/cdmft/wfit (evaluated with cdmft_rho.py).
cd "$(dirname "$0")/../.."; O=../data/cdmft; mkdir -p $O/wfit; PY=${PY:-python}; export NBK=2 ANDERSON=4 MIX=.8 TOL=1e-4 ITER=40 BETA=314.159 WP=0 WC=7.5
for s in "wa 0 0" "wb -0.3 0.2" "hg -0.19 0.18" "xu -0.2 0"; do set -- $s; for x in 125 160; do q=$1_$x; [ $q = wb_160 ] && q=wb_125; [ -f $O/wfit/$1${x}_wang.json ] || $PY cdmft_k.py $2 $3 0.${x%0} $O/wfit/$1${x}_wang.json 8 $O/${q}_nk64.json > $O/wfit/$1${x}_wang.out 2>&1; done; done
