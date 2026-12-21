#!/bin/bash
# 20.12.2026 Xu test, second size: 16x8 (Xu supercell), U 8, t' -0.2, 56+56 (hole doping 1/8).
# yc: canonical, APBC-y (closed shell, gap 0.083) + eval; convert at the training twist (0.094, 0.074) (wind 0):
# yb = projected d-BCS (Delta0 0.02 start, pairing free, Nq 16, mu centering), yn = yc with Delta = 0 (mu0 in the gap of each twist).
# v2 22:40: yb evaluations with burn-in mu centering (--mu_center 0.1) and neval 160 (sign 0.011 -> 0.035; projected sampling 0.056, Delta_prop=0 0.044:
# the low sign is intrinsic to the paired state at U 8, not the reweighting).
# Then E, P_d, P_d^vert at 10 twists (yb, yn), then stiffness d<J>/dA (twisted base) for yb at 10 and yn at 4 twists.
cd /workspace/ahm
while [ ! -f setup.done ]; do [ -f setup.failed ] && exit 1; sleep 20; done
source env.sh
export JAX_PLATFORMS=cuda XLA_PYTHON_CLIENT_PREALLOCATE=false VAFQMC_QR=2
H="16 8 56 56 8.0 --tp -0.2 --apbcy --af 0.05 --af0 0.0 --f32 --chains 512 --chunk 64 --nsub 4 --sr_eps 0.01 --kl 0.01 --maxstep 1 --mf 4 --tau 0.5 --burn 200 --every 10 --phi_gap 0.03"
[ -f yc.json ] || { echo "yc $(date -u)" >> job.log; python -u vafqmc_par.py $H --lr 0.3 --decay 150 --kl_decay --iters 300 --navg 50 --neval 0 --seed 5201 yc > yc.out 2>&1; }
[ -f yc.json ] && [ ! -f yc_ev.json ] && { echo "yc_ev $(date -u)" >> job.log; python -u vafqmc_par.py $H --init yc.pkl --iters 0 --neval 120 --pair --seed 5202 yc_ev > yc_ev.out 2>&1; }
[ -f yc.json ] || exit 1
TWIST=0.094,0.074 python can2nambu.py yc.pkl yc2n_b.pkl 16 8 112 0.02 > yc2n_b.txt 2>&1
TWIST=0.094,0.074 python can2nambu.py yc.pkl yc2n_n.pkl 16 8 112 0.0 > yc2n_n.txt 2>&1
python mu_twists.py yc2n_n.pkl 16 8 112 < twists.txt > mu_n.txt
C="16 8 56 56 8.0 --tp -0.2 --nambu --mf 4 --tau 0.5 --nproj 16 --n0 112 --f32 --chains 512 --nsub 4 --burn 200 --every 10"
[ -f yb.json ] || { echo "yb $(date -u)" >> job.log; python -u vafqmc_par.py $C --init yc2n_b.pkl --tsx 0.094 --tsy 0.074 --mu_center 0.1 --chunk 32 --sr_eps 0.01 --kl 0.01 --maxstep 0.05 --phi_gap 0.0 --lr 0.1 --decay 150 --navg 30 --iters 150 --neval 0 --seed 5203 yb > yb.out 2>&1; }
EV="--chunk 32 --iters 0 --neval 120 --pair --burn 100"
while read sx sy mu gap; do
  [ ! -f yn_${sx}_${sy}.json ] && { echo "yn_${sx}_${sy} $(date -u)" >> job.log; python -u vafqmc_par.py $C $EV --init yc2n_n.pkl --set alpha0:3=$mu --tsx $sx --tsy $sy --seed 53$RANDOM yn_${sx}_${sy} > yn_${sx}_${sy}.out 2>&1; }
  [ -f yb.json ] && [ ! -f yb_${sx}_${sy}.json ] && { echo "yb_${sx}_${sy} $(date -u)" >> job.log; python -u vafqmc_par.py $C $EV --neval 160 --mu_center 0.1 --init yb.pkl --tsx $sx --tsy $sy --seed 52$RANDOM yb_${sx}_${sy} > yb_${sx}_${sy}.out 2>&1; }
done < mu_n.txt
RV="--chunk 8 --iters 0 --neval 120 --rho_a --burn 100"
while read sx sy mu gap; do
  [ -f yb.json ] && [ ! -f ybr_${sx}_${sy}.json ] && { echo "ybr_${sx}_${sy} $(date -u)" >> job.log; python -u vafqmc_par.py $C $RV --mu_center 0.1 --init yb.pkl --tsx $sx --tsy $sy --seed 54$RANDOM ybr_${sx}_${sy} > ybr_${sx}_${sy}.out 2>&1; }
done < mu_n.txt
head -4 mu_n.txt | while read sx sy mu gap; do
  [ ! -f ynr_${sx}_${sy}.json ] && { echo "ynr_${sx}_${sy} $(date -u)" >> job.log; python -u vafqmc_par.py $C $RV --init yc2n_n.pkl --set alpha0:3=$mu --tsx $sx --tsy $sy --seed 55$RANDOM ynr_${sx}_${sy} > ynr_${sx}_${sy}.out 2>&1; }
done
echo "done $(date -u)" >> job.log; date > job3090.done
exec bash idle20.sh
