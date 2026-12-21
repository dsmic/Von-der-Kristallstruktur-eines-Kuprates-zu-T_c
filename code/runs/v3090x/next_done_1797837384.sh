#!/bin/bash
# 21.12. 02:30 stripe + pairing on 16x8 (U 8, t' -0.2, 56+56): half-filled stripe ys8 (canonical, APBC-y, E/N -0.74711(43)) converted to
# Nambu at the equivalent uniform twist (0, -0.5): ysn = stripe without pairing (reference in the same code path), ysb = stripe + projected
# d-BCS (Delta0 0.02 start, pairing free, Nq 16, mu centring). Then the sign/training-quality check (next_sign part).
rm -f pulled
cd /workspace/ahm; source env.sh
export JAX_PLATFORMS=cuda XLA_PYTHON_CLIENT_PREALLOCATE=false VAFQMC_QR=2
TWIST=0,-0.5 python can2nambu.py ys8.pkl ys8b.pkl 16 8 112 0.02 > ys8b.txt 2>&1
TWIST=0,-0.5 python can2nambu.py ys8.pkl ys8n.pkl 16 8 112 0.0 > ys8n.txt 2>&1
C="16 8 56 56 8.0 --tp -0.2 --nambu --stripe 8 --stripe_dir x --mf 4 --tau 0.5 --nproj 16 --n0 112 --f32 --chains 512 --nsub 4 --burn 200 --every 10 --tsx 0 --tsy -0.5"
[ -f ysb.json ] || { echo "ysb $(date -u)" >> job.log; python -u vafqmc_par.py $C --init ys8b.pkl --mu_center 0.1 --chunk 32 --sr_eps 0.01 --kl 0.01 --maxstep 0.05 --phi_gap 0.0 --lr 0.1 --decay 150 --navg 30 --iters 150 --neval 0 --seed 6001 ysb > ysb.out 2>&1; }
EV="--chunk 32 --iters 0 --neval 160 --pair --corr --burn 100"
[ -f ysn_ev.json ] || { echo "ysn_ev $(date -u)" >> job.log; python -u vafqmc_par.py $C $EV --init ys8n.pkl --seed 6002 ysn_ev > ysn_ev.out 2>&1; }
[ -f ysb.json ] && [ ! -f ysb_ev.json ] && { echo "ysb_ev $(date -u)" >> job.log; python -u vafqmc_par.py $C $EV --mu_center 0.1 --init ysb.pkl --seed 6003 ysb_ev > ysb_ev.out 2>&1; }
echo "stripe+BCS done $(date -u)" >> job.log
C="16 8 56 56 8.0 --tp -0.2 --nambu --mf 4 --tau 0.5 --nproj 16 --n0 112 --f32 --chains 512 --nsub 4 --burn 200 --every 10"
[ -f yb2.json ] || { echo "yb2 $(date -u)" >> job.log; python -u vafqmc_par.py $C --init yc2n_b.pkl --tsx 0.094 --tsy 0.074 --mu_center 0.1 --nsub_max 16 --chunk 32 --sr_eps 0.01 --kl 0.01 --maxstep 0.05 --phi_gap 0.0 --lr 0.1 --decay 150 --navg 30 --iters 150 --neval 0 --seed 5901 yb2 > yb2.out 2>&1; }
echo "0.094 0.074" | python mu_twists.py yc2n_n.pkl 16 8 112 > mu_t0.txt; read sx sy mu gap < mu_t0.txt
EV="--chunk 32 --iters 0 --neval 160 --pair --burn 100 --tsx 0.094 --tsy 0.074"
[ -f yn_t0.json ] || { echo "yn_t0 $(date -u)" >> job.log; python -u vafqmc_par.py $C $EV --init yc2n_n.pkl --set alpha0:3=$mu --seed 5902 yn_t0 > yn_t0.out 2>&1; }
for T in yb yb2; do [ -f $T.json ] && [ ! -f ${T}_t0.json ] && { echo "${T}_t0 $(date -u)" >> job.log; python -u vafqmc_par.py $C $EV --mu_center 0.1 --init $T.pkl --seed 590$RANDOM ${T}_t0 > ${T}_t0.out 2>&1; }; done
echo "sign check done $(date -u)" >> job.log
