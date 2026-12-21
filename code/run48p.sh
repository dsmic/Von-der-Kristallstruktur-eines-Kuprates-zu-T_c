#!/bin/bash
ROOT="$(cd "$(dirname "$0")/.." && pwd)"   # project root (from the script location)
# 4x8 14+14 U=8 (HFDS -24.426, NQS -24.415): parallel Adam, 32768 samples/it; tau 0.5 from oi48_t05b (-24.223), tau 1.0 AF start
source ~/anaconda3/etc/profile.d/conda.sh; conda activate NetKet
cd $ROOT/vafqmc
C="--ndev 8 --chains 4096 --chunk 256 --nsub 8 --adam --maxstep 10 --every 20 --neval 32"
python vafqmc_par.py 4 8 14 14 8.0 pp48_t05 --L 4 --tau 0.5 --init oi48_t05b.pkl --iters 600 --lr 1e-3 --burn 100 --seed 31 $C > pp48_t05.out 2>&1 &
python vafqmc_par.py 4 8 14 14 8.0 pp48_t10 --L 8 --tau 1.0 --af 0.5 --iters 600 --lr 1e-3 --burn 200 --seed 32 $C > pp48_t10.out 2>&1 &
wait; date > run48p.done
