#!/bin/bash
# 23.12.2026: check of the stiffness against exact diagonalisation near the relevant doping: 4x4, 7+7 (doping 1/8), U = 8, periodic. Hg hoppings t' -0.19, t'' 0.18 (closed
# shell, gap 2.2) and Xu hoppings t' -0.2, t'' 0 (gap 0.8). NQS (box, GPU): ground state, then retrained at the twist A = 0.1 (theta 0.4); rho = <dH/dA> / (4 N A).
# ED: code/ed_lanczos_tt.py, data/ed/hg44.
cd ~/tmp/hg44; export XLA_PYTHON_CLIENT_MEM_FRACTION=0.95; PY=${PY:-python}
B="--d 32 --layers 4 --heads 4 --cy --ns 2048 --chains 1024 --neval 131072 --chunk 1024"
r() { [ -f $1.json ] && return; echo "$1 $(date)" >> hg44.log; T=$1; A=$2; shift 2; $PY -u nqs_sbp.py 4 4 7 7 8 $A $T $B "$@" > $T.out 2>&1; }
for s in "hg -0.19 0.18" "xu -0.2 0.0"; do set -- $s; H="--tp $2 --tpp $3"
  r n${1}_A0 0.0 $H --iters 700 --decay 250
  r n${1}_A0c 0.0 $H --iters 250 --decay 120 --init n${1}_A0.mpack
  r n${1}_A0.1 0.1 $H --iters 400 --decay 200 --init n${1}_A0.mpack --current
done
date > hg44.done
