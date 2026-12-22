#!/bin/bash
# vast RTX 3060, 22.12.2026: 24x6 at the Xu point (63+63), current along y, A_y modulated along x (q = 2pi/24). (1) paired state xb (12x12 parameters) at the
# four PBC/APBC points, second block (b; blocks a and c on the box, run_elong_rho3.sh); (2) unpaired state (Delta 0, mu0 in the gap) at 10 generic twists.
cd /workspace/ahm
while [ ! -f setup.done ]; do [ -f setup.failed ] && exit 1; sleep 10; done
source env.sh; export XLA_PYTHON_CLIENT_PREALLOCATE=false VAFQMC_QR=2 JAX_PLATFORMS=cuda
C="24 6 63 63 8.0 --tp -0.2 --nambu --mf 4 --tau 0.5 --nproj 16 --n0 126 --f32 --ndev 1 --chains 512 --nsub 4 --iters 0 --burn 100 --rho_a --rho_q 1 --rho_dir y --chunk 4"
s=6600
for j in "0 0" "-0.5 0" "0 -0.5" "-0.5 -0.5"; do
  set -- $j; T=el2_24x6_$1_$2_b; s=$((s+1))
  [ -f $T.json ] || { echo "$T $(date -u)" >> job.log; python -u vafqmc_par.py $C --neval 120 --mu_center 0.1 --init xb.pkl --tsx=$1 --tsy=$2 --seed $s $T > $T.out 2>&1; }
done
while read sx sy mu gap; do
  T=en_24x6_${sx}_${sy}; s=$((s+1))
  [ -f $T.json ] || { echo "$T $(date -u)" >> job.log; python -u vafqmc_par.py $C --neval 40 --init xc2n_n.pkl --set alpha0:3=$mu --tsx $sx --tsy $sy --seed $s $T > $T.out 2>&1; }
done < mu_n246.txt
echo "done $(date -u)" >> job.log
exec bash idle20.sh
