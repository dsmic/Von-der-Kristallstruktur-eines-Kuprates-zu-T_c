#!/bin/bash
ROOT="$(cd "$(dirname "$0")/.." && pwd)"   # project root (from the script location)
# 12x6 Hg model APBC-x 30+30, t' -0.19, t'' 0.18, U 8 (NQS tx126_A0: -61.6043(78), varE 3.85) + 4x8 optimisation continued
source ~/anaconda3/etc/profile.d/conda.sh; conda activate NetKet; export JAX_PLATFORMS=cpu
cd $ROOT/vafqmc
M="12 6 30 30 8.0 --tp -0.19 --tpp 0.18 --apbcx"
C="--chains 2048 --burn 200 --chunk 256 --neval 32 --sweeps 2"
python vafqmc_ising.py $M p126_tau0.5 --L 4 --tau 0.5 --seed 11 $C > p126_tau0.5.out 2>&1 &
python vafqmc_ising.py $M p126_tau1.0 --L 8 --tau 1.0 --seed 12 $C > p126_tau1.0.out 2>&1 &
python vafqmc_ising.py $M o126_t05 --L 4 --tau 0.5 --seed 13 --iters 300 --every 20 --lr 5e-4 --chains 2048 --burn 200 --chunk 256 --neval 32 --sweeps 1 > o126_t05.out 2>&1 &
python vafqmc_ising.py 4 8 14 14 8.0 oi48_t05b --L 4 --tau 0.5 --init oi48_t05.pkl --iters 500 --every 25 --lr 5e-4 --sweeps 1 --seed 14 --chains 4096 --burn 100 --chunk 512 --neval 32 > oi48_t05b.out 2>&1 &
wait; date > run126.done
