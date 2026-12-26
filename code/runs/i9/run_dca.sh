#!/bin/bash
# 26.12.2026 (i9): DCA on 2x2 (cdmft_dca.py) with 16 bath orbitals. Checks: Mott insulator (stiffness 0), attractive model U -4 (DQMC 0.157(4)); then the four hoppings at doping 0.125 with the bath fit of
# Wang et al. and with ours, started from the cellular results. Usage: run_dca.sh [PID to wait for]
cd "$(dirname "$0")/../.."; O=../data/cdmft/dca; mkdir -p $O; PY=${PY:-python}; while [ -n "$1" ] && kill -0 $1 2>/dev/null; do sleep 10; done; export NBK=2 ITER=50 TOL=1e-4 MIX=.7 ANDERSON=4
go() { [ -f $O/$1.json ] || $PY cdmft_dca.py $2 $3 $4 $O/$1.json $5 $6 > $O/$1.out 2>&1; echo "$1: $(grep -c ^it $O/$1.out) iterations | $(grep ^it $O/$1.out | tail -1 | cut -c1-140) | $(tail -1 $O/$1.out)" >> $O/dca.log; }
echo '{"p": [-2.5, 0.8, 0, 2.5, 0.5, 0, 2.5, 0.8, 0, -2.5, 0.5, 0, -2.5, 0.6, 0, 2.5, 0.6, 0], "mu": 4.0}' > $O/start_mott.json
FIXMU=1 ANDERSON=0 WC=4 go mott8 0 0 0 8 $O/start_mott.json; PAIR=s KAPPA=1 BETA=314.159 WP=0 WC=7.5 go attr_wang 0 0 0.125 -4 ../data/cdmft/attr/wang.json
for s in "wa 0 0" "xu -0.2 0" "hg -0.19 0.18" "wb -0.3 0.2"; do set -- $s; BETA=314.159 WP=0 WC=7.5 go $1_wang $2 $3 0.125 8 ../data/cdmft/wfit/${1}125_wang.json; done
for s in "wa 0 0" "xu -0.2 0" "hg -0.19 0.18" "wb -0.3 0.2"; do set -- $s; go $1_ours $2 $3 0.125 8 ../data/cdmft/$1_125_nk64.json; done; date > $O/done
