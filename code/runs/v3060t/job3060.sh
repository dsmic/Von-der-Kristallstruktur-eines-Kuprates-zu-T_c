#!/bin/bash
# 20.12.2026 positive control for twisted Nambu VAFQMC: attractive 8x8 U=-4, 28+28 (a88b: projected s-wave BCS, E -166.348(15)).
# E(theta_x) with fixed parameters for pair winding n = 0 and 1 (SC: two parabolas crossing at theta = pi/2 -> period pi = h/2e,
# curvature = superfluid weight), unpaired reference (Delta0 = Delta = 0), and rho_a (adiabatic) at theta = 0.
cd /workspace/ahm; source env.sh
export JAX_PLATFORMS=cuda XLA_PYTHON_CLIENT_PREALLOCATE=false VAFQMC_QR=2
C="8 8 28 28 -4.0 --nambu --mf 4 --tau 0.5 --nproj 12 --n0 56 --f32 --chains 512 --nsub 4 --burn 100 --every 10 --chunk 32 --iters 0 --neval 80"
T=pc_rho0; [ -f $T.json ] || { echo "$T $(date -u)" >> job.log; python -u vafqmc_par.py $C --init a88b.pkl --rho_a --chunk 8 --seed 301 $T > $T.out 2>&1; }
for s in 0.0 0.05 0.1 0.15 0.2 0.25 0.3 0.35 0.4 0.45 -0.5; do
  for n in 0 1; do
    T=pc_s${s}_n$n; [ -f $T.json ] || { echo "$T $(date -u)" >> job.log; python -u vafqmc_par.py $C --init a88b.pkl --tsx $s --wind $n,0 --seed 31$RANDOM $T > $T.out 2>&1; }
  done
  T=pc_free_s$s; [ -f $T.json ] || { echo "$T $(date -u)" >> job.log; python -u vafqmc_par.py $C --init a88b.pkl --set alpha0:4=0,alpha:5=0 --tsx $s --wind 0,0 --seed 32$RANDOM $T > $T.out 2>&1; }
done
echo "done $(date -u)" >> job.log; date > job3060.done
exec bash idle20.sh
