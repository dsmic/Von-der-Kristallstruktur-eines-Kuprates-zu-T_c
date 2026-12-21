#!/bin/bash
# 20.12. 02:30: stability test of the converged canonical closed-shell state against d-wave pairing (Nambu, projected N0 116):
# convert cs_can -> Nambu (Delta0 0.02, Delta 0, mu0 for <N> 116), check E (must match canonical) and <s>, then train Delta0/Delta free.
rm -f pulled
cd /workspace/ahm; source env.sh
export JAX_PLATFORMS=cuda XLA_PYTHON_CLIENT_PREALLOCATE=false VAFQMC_QR=2
C="12 12 58 58 4.0 --apbcx --nambu --mf 4 --tau 0.5 --af0 0.0 --nproj 16 --n0 116 --f32 --chains 512 --nsub 4 --burn 200 --every 10"
python can2nambu.py cs_can.pkl cs_c2n.pkl 12 12 116 0.02 apbcx > cs_c2n_conv.out 2>&1
echo "cs_c2n_ev $(date -u)" >> job.log
python -u vafqmc_par.py $C --init cs_c2n.pkl --chunk 16 --iters 0 --neval 40 --seed 5821 cs_c2n_ev > cs_c2n_ev.out 2>&1
echo "cs_c2n_sc $(date -u)" >> job.log
python -u vafqmc_par.py $C --init cs_c2n.pkl --freeze alpha:4 --sign_target 0.1 --chunk 16 --sr_eps 0.01 --kl 0.01 --maxstep 0.05 --phi_gap 0.0 --lr 0.1 --decay 150 --navg 30 --iters 100 --neval 0 --seed 5822 cs_c2n_sc > cs_c2n_sc.out 2>&1
[ -f cs_c2n_sc.json ] && { echo "cs_c2n_sc_pair $(date -u)" >> job.log; python -u vafqmc_par.py $C --init cs_c2n_sc.pkl --chunk 32 --iters 0 --neval 160 --pair --seed 5823 cs_c2n_sc_pair > cs_c2n_sc_pair.out 2>&1; }
