#!/bin/bash
# Example of notes/tutorial_nqs.md: 4x4, 5+5, U = 8, t' = 0, small network (d 16, 2 layers, 2 heads), CPU. ED: E(A=0) = -17.510367, E(0.1) = -17.467221, E(0.2) = -17.340297
ROOT="$(cd "$(dirname "$0")/../../.." && pwd)"; mkdir -p "$ROOT/data/nqs/tut44"; cd "$ROOT/data/nqs/tut44"
source ~/anaconda3/etc/profile.d/conda.sh; conda activate NetKet; export JAX_PLATFORMS=cpu
P="python $ROOT/code/nqs_sbp.py 4 4 5 5 8"
N="--d 16 --layers 2 --heads 2 --cy --ns 2048 --chains 1024 --neval 65536"
$P 0 ex_A0 $N --iters 600 --decay 200 --current --eloc > ex_A0.out 2>&1 &
$P 0 ex_slater $N --iters 600 --decay 200 --slater > ex_slater.out 2>&1 &
wait
$P 0.1 ex_A0.1 $N --init ex_A0.mpack --iters 300 --decay 150 --current > ex_A0.1.out 2>&1 &
$P 0.2 ex_A0.2 $N --init ex_A0.mpack --iters 300 --decay 150 --current > ex_A0.2.out 2>&1 &
wait; date > tut.done
