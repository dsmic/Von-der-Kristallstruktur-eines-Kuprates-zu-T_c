#!/bin/bash
# 21.12. 09:30 stripe + pairing on 12x12 (U 8, t' -0.2, 63+63) at twist (0, 0.13): canonical stripe xs12t (spin period 12 / charge period 6,
# E/N -0.74032(38)) converted to Nambu (aufbau orbitals at the twist; the canonical state had adiabatically tracked orbitals -> different
# state, so both variants are trained in the Nambu path): xsn = stripe, pairing ~off (Delta0 0.002 frozen, Delta_prop 0), xsb = stripe + d-BCS.
rm -f pulled
cd /workspace/ahm; source env.sh
export JAX_PLATFORMS=cuda XLA_PYTHON_CLIENT_PREALLOCATE=false VAFQMC_QR=2
C="12 12 63 63 8.0 --tp -0.2 --nambu --stripe 12 --stripe_dir x --mf 4 --tau 0.5 --nproj 16 --n0 126 --f32 --chains 512 --nsub 4 --burn 200 --every 10 --tsx 0 --tsy 0.13"
TR="--mu_center 0.1 --chunk 16 --sr_eps 0.01 --kl 0.01 --maxstep 0.05 --phi_gap 0.0 --lr 0.1 --decay 150 --navg 30 --iters 150 --neval 0"
[ -f xsn.json ] || { echo "xsn $(date -u)" >> job.log; python -u vafqmc_par.py $C $TR --init xs12t_nb.pkl --set alpha0:4=0.002,alpha:5=0 --freeze alpha0:4,alpha:5 --seed 6101 xsn > xsn.out 2>&1; }
[ -f xsb.json ] || { echo "xsb $(date -u)" >> job.log; python -u vafqmc_par.py $C $TR --init xs12t_nb.pkl --seed 6102 xsb > xsb.out 2>&1; }
EV="--chunk 16 --iters 0 --neval 160 --pair --burn 100 --mu_center 0.1"
for T in xsn xsb; do [ -f $T.json ] && [ ! -f ${T}_ev.json ] && { echo "${T}_ev $(date -u)" >> job.log; python -u vafqmc_par.py $C $EV --init $T.pkl --seed 61$RANDOM ${T}_ev > ${T}_ev.out 2>&1; }; done
echo "x12 stripe+BCS done $(date -u)" >> job.log
