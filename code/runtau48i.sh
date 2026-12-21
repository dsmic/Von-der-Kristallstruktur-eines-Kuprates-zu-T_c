#!/bin/bash
ROOT="$(cd "$(dirname "$0")/.." && pwd)"   # project root (from the script location)
# tau extrapolation 4x8, small tau on the i9 (float64, 16 host devices): tau 0.25 (L2), 0.375 (L3)
source ~/anaconda3/etc/profile.d/conda.sh; conda activate NetKet; cd $ROOT/vafqmc
for tl in "0.25 2" "0.375 3"; do set -- $tl
python vafqmc_par.py 4 8 14 14 8.0 tz48_t$1 --ndev 16 --L $2 --tau $1 --af 0.5 --chains 4096 --chunk 256 --nsub 8 --adam --lr 1e-3 --maxstep 10 --iters 400 --every 20 --burn 200 --seed 7$2 --neval 640 > tz48_t$1.out 2>&1
done; date > runtau48i.done
