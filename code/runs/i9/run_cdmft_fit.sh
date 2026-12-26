#!/bin/bash
# 26.12.2026 (i9): how much does the stiffness depend on the choice of the bath fit? 16 bath orbitals, doping 0.125; WP: weight 1 / w^WP of the frequencies (default 0.5), WC: highest frequency (default 2 t).
# Usage: run_cdmft_fit.sh PID (starts when that process has ended). Results data/cdmft/fit/, stiffness with cdmft_rho.py.
cd "$(dirname "$0")/../.."; O=../data/cdmft; mkdir -p $O/fit; while [ -n "$1" ] && kill -0 $1 2>/dev/null; do sleep 15; done; export NBK=2 ANDERSON=4 MIX=.8 TOL=5e-4; PY=${PY:-python}
for s in "wb -0.3 0.2" "hg -0.19 0.18" "xu -0.2 0" "wa 0 0"; do set -- $s; for f in "0.5 2" "0 2" "1 2" "0.5 1" "0.5 4" "1 4" "0 4"; do set -- $s $f; N=$O/fit/$1_wp$4_wc$5; [ -f $N.json ] || WP=$4 WC=$5 $PY cdmft_k.py $2 $3 0.125 $N.json 8 $O/$1_125_nk64.json > $N.out 2>&1; done; $PY cdmft_rho.py $O/fit/$1_wp*.json >> $O/fit/rho.txt 2>&1; done; date > $O/fit/done
