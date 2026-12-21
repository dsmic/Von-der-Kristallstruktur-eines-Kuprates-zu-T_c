#!/bin/bash
ROOT="$(cd "$(dirname "$0")/.." && pwd)"   # project root (from the script location)
# parallel: 4x8 tau 0.5 cross-check (Ising other seed/4 sweeps; continuous eps), Ising AF trial at tau 1.0, Ising optimisation tau 0.5
source ~/anaconda3/etc/profile.d/conda.sh; conda activate NetKet; export JAX_PLATFORMS=cpu
cd $ROOT/vafqmc
C="--chains 4096 --burn 200 --chunk 512 --neval 32"
export XLA_FLAGS="--xla_cpu_multi_thread_eigen=true intra_op_parallelism_threads=6"
python vafqmc_ising.py 4 8 14 14 8.0 i48_tau0.5_s5 --L 4 --tau 0.5 --sweeps 4 --seed 5 $C > i48_tau0.5_s5.out 2>&1 &
python vafqmc.py 4 8 14 14 8.0 g48_tau0.5_e0.3 --L 4 --tau 0.5 --eps -0.3 --iters 0 --seed 6 $C > g48_tau0.5_e0.3.out 2>&1 &
python vafqmc_ising.py 4 8 14 14 8.0 i48_tau1.0_af --L 8 --tau 1.0 --af 0.5 --sweeps 2 --seed 7 $C > i48_tau1.0_af.out 2>&1 &
python vafqmc_ising.py 4 8 14 14 8.0 oi48_t05 --L 4 --tau 0.5 --iters 300 --every 20 --lr 5e-4 --sweeps 1 --seed 8 --chains 4096 --burn 200 --chunk 512 --neval 32 > oi48_t05.out 2>&1 &
wait; date > diag84c.done
