#!/bin/bash
ROOT="$(cd "$(dirname "$0")/../../../.." && pwd)"   # project root (from the script location)
export JAX_PLATFORMS=cpu PYTHONPATH=$ROOT/code
PY=$HOME/anaconda3/envs/NetKet/bin/python
C=$ROOT/code/nqs_sbp.py
O="--iters 0 --current --neval 65536 --evalpart 16384 --chains 1024 --chunk 1024"
$PY $C 4 4 5 5 8 0.2 c02 --init p44n5_A0.2.mpack $O > c02.out 2>&1
$PY $C 4 4 5 5 8 0.1 c01 --init p44n5_A0.1.mpack $O > c01.out 2>&1
$PY $C 4 4 5 5 8 0.2 c02cy --cy --init p44n5_A0.2_cy.mpack $O > c02cy.out 2>&1
$PY $C 4 4 5 5 8 0.0 c00 --init p44n5_A0c.mpack $O > c00.out 2>&1
echo done > run.done
