#!/bin/bash
# 21.12. transverse test, Xu point 12x12 (U 8, t' -0.2, 63+63): twist-averaged rho_T(q = 2pi/12) (x and y) of the paired (xb, homogeneous
# projected d-BCS) and the unpaired (xn, Delta 0, mu0 in each gap) state at the 10 twists. SC: rho_T(q->0) -> D_s > 0; metal: free-like
# (small/negative). Free-gas reference at the same twists computed locally. GPUs: one job per GPU (CUDA_VISIBLE_DEVICES), lines split.
cd /workspace/ahm
while [ ! -f setup.done ]; do [ -f setup.failed ] && exit 1; sleep 20; done
source env.sh
export XLA_PYTHON_CLIENT_PREALLOCATE=false VAFQMC_QR=2 JAX_PLATFORMS=cuda
C="12 12 63 63 8.0 --tp -0.2 --nambu --mf 4 --tau 0.5 --nproj 16 --n0 126 --f32 --chains 512 --nsub 4 --burn 100 --every 10"
RV="--chunk 4 --iters 0 --neval 120 --rho_a --rho_q 1 --rho_q_only"
NG=$(nvidia-smi -L | wc -l)
worker() {  # $1 = gpu index: takes every NG-th line
  g=$1; k=0
  while read sx sy mu gap; do
    if [ $((k % NG)) -eq $g ]; then
      [ -f xbT_${sx}_${sy}.json ] || { echo "xbT_${sx}_${sy} gpu$g $(date -u)" >> job.log; CUDA_VISIBLE_DEVICES=$g python -u vafqmc_par.py $C $RV --mu_center 0.1 --init xb.pkl --tsx $sx --tsy $sy --seed 71$RANDOM xbT_${sx}_${sy} > xbT_${sx}_${sy}.out 2>&1; }
      [ -f xnT_${sx}_${sy}.json ] || { echo "xnT_${sx}_${sy} gpu$g $(date -u)" >> job.log; CUDA_VISIBLE_DEVICES=$g python -u vafqmc_par.py $C $RV --init xc2n_n.pkl --set alpha0:3=$mu --tsx $sx --tsy $sy --seed 72$RANDOM xnT_${sx}_${sy} > xnT_${sx}_${sy}.out 2>&1; }
    fi
    k=$((k + 1))
  done < mu_n.txt
}
for g in $(seq 0 $((NG - 1))); do worker $g & done; wait
echo "done $(date -u)" >> job.log; date > jobtrans.done
exec bash idle20.sh
