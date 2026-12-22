#!/bin/bash
# Box, 21.12.2026: waits for run_ysb_rho.sh, then Xu point 12x12 (63+63, twist (0,0.13)), stripe P=12 (3/4 filled): transverse stiffness
# rho_T(q = 2pi/12) of stripe + pairing (xsb) and of the unpaired stripe (xsn). Evaluation only; settings as data/nqs/vtrans (xbT/xnT).
cd "$(dirname "$0")"
until [ -f all.done ]; do sleep 60; done
source ~/anaconda3/etc/profile.d/conda.sh; conda activate NetKet
export JAX_PLATFORMS=cuda XLA_PYTHON_CLIENT_PREALLOCATE=false VAFQMC_QR=2 JAX_DEFAULT_MATMUL_PRECISION=highest
C="12 12 63 63 8.0 --tp -0.2 --nambu --stripe 12 --stripe_dir x --mf 4 --tau 0.5 --nproj 16 --n0 126 --f32 --ndev 1 --chains 512 --nsub 4 --tsx 0 --tsy 0.13 --mu_center 0.1"
R="--iters 0 --burn 100 --neval 120 --rho_a --rho_q 1 --rho_q_only"
for t in xsbT:xsb:6201 xsnT:xsn:6202; do
  IFS=: read T I S <<< "$t"
  for ch in 4 2; do   # chunk 2 only if chunk 4 fails (8 GB card)
    [ -f $T.json ] || python -u vafqmc_par.py $C $R --chunk $ch --init $I.pkl --seed $S $T > ${T}_c$ch.out 2>&1
  done
done
date > all2.done
