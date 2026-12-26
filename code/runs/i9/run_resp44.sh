#!/bin/bash
# 24.12.2026 (i9): response parameters (field_response.py) of the 4x4 states, 7+7, U 8, periodic: how much of the missing response do one-body field parameters recover? Two jobs in parallel.
cd "$(dirname "$0")/../.."; export JAX_PLATFORMS=cpu; O=../data/nqs/resp44; mkdir -p $O
one() { read -r c s tp tpp n t <<< "$1"; taskset -c $((c * 12))-$((c * 12 + 11)) nice ${PY:-python} -u field_response.py 4 4 7 7 8 $tp $tpp $n $t ../data/nqs/i9_hg44/v${s}_t$t.pkl $O/${s}_t$t.npz ${NB:-600} 256 > $O/${s}_t$t.out 2>&1; }
( for v in "0.5 4" "0.25 3" "1.0 6"; do set -- $v; one "0 xu -0.2 0.0 $2 $1"; done ) & ( for v in "0.5 4" "0.25 3" "1.0 6"; do set -- $v; one "1 hg -0.19 0.18 $2 $1"; done ) & wait
