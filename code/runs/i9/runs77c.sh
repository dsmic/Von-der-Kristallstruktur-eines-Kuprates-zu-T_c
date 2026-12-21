#!/bin/bash
ROOT="$(cd "$(dirname "$0")/../../.." && pwd)"   # project root (from the script location)
# 4x4 7+7 U=8: Fortsetzung s77_dwp (d-Saat + Spinprojektion, -11.657, Fidelity 0.74, fiel bei it 1000 noch) um 1000 it, i9-CPU.
# Wartet auf s66.done (CPU nicht doppelt belegen). ED -11.868836.
cd $ROOT/data/nqs/i9
until test -f s66.done; do sleep 120; done
export JAX_PLATFORMS=cpu
S="--dw 0.8 --spinproj --d 32 --layers 4 --heads 4 --ns 2048 --chains 1024 --neval 32768 --evalpart 16384 --every 50 --iters 1000 --decay 300"
$HOME/anaconda3/envs/NetKet/bin/python ../../../code/nqs_sbp.py 4 4 7 7 8 0 s77_dwpc --init s77_dwp.mpack $S > s77_dwpc.out 2>&1
touch s77c.done
