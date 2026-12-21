#!/bin/bash
# 20.12.2026 Xu test phase 1 (12x12, U 8, t' -0.2, 63+63 = hole doping 1/8; Xu et al. 2024: Delta_d = 0.017(3) -> P_d(inf) = 4 Delta_d^2 = 1.2e-3).
# Train at the generic twist (0.11, 0.19) (shared parameters): xb = projected d-BCS (pairing free), xn = normal (Delta0 = Delta = 0, t'0 t''0 mu0
# frozen = Slater of the twisted free h). Then evaluate E, P_d, P_d^vert at 10 quasi-random twists (normal: mu0 in the gap of each twist).
rm -f pulled
cd /workspace/ahm; source env.sh
export JAX_PLATFORMS=cuda XLA_PYTHON_CLIENT_PREALLOCATE=false VAFQMC_QR=2
C="12 12 63 63 8.0 --tp -0.2 --nambu --mf 4 --tau 0.5 --af0 0.0 --nproj 8 --n0 126 --f32 --chains 512 --nsub 4 --burn 200 --every 10"
TR="--chunk 16 --sr_eps 0.01 --kl 0.01 --maxstep 0.05 --phi_gap 0.0 --lr 0.1 --decay 150 --navg 30 --iters 150 --neval 0 --mu_center 0.1"
[ -f xb.json ] || { echo "xb $(date -u)" >> job.log; python -u vafqmc_par.py $C $TR --tsx 0.11 --tsy 0.19 --mu0 -0.74650 --dd0 0.1 --seed 4101 xb > xb.out 2>&1; }
[ -f xn.json ] || { echo "xn $(date -u)" >> job.log; python -u vafqmc_par.py $C $TR --tsx 0.11 --tsy 0.19 --mu0 -0.74289 --dd0 0.0 --freeze alpha0:0,alpha0:1,alpha0:3,alpha0:4,alpha:5 --seed 4102 xn > xn.out 2>&1; }
EV="--chunk 16 --iters 0 --neval 120 --pair --burn 100"
while read sx sy mu gap; do
  [ -f xb.json ] && [ ! -f xb_${sx}_${sy}.json ] && { echo "xb_${sx}_${sy} $(date -u)" >> job.log; python -u vafqmc_par.py $C $EV --init xb.pkl --tsx $sx --tsy $sy --seed 42$RANDOM xb_${sx}_${sy} > xb_${sx}_${sy}.out 2>&1; }
  [ -f xn.json ] && [ ! -f xn_${sx}_${sy}.json ] && { echo "xn_${sx}_${sy} $(date -u)" >> job.log; python -u vafqmc_par.py $C $EV --init xn.pkl --set alpha0:3=$mu --tsx $sx --tsy $sy --seed 43$RANDOM xn_${sx}_${sy} > xn_${sx}_${sy}.out 2>&1; }
done <<'TW'
0.000 -0.167 -0.74899 0.0806
-0.250 0.167 -0.74278 0.0758
0.250 -0.389 -0.74703 0.0107
-0.375 -0.056 -0.72615 0.0320
0.125 0.278 -0.75242 0.0411
-0.125 -0.278 -0.75242 0.0411
0.375 0.056 -0.72615 0.0320
-0.438 0.389 -0.76295 0.0220
0.062 -0.463 -0.69778 0.0142
-0.188 -0.130 -0.73622 0.0366
TW
echo "xu done $(date -u)" >> job.log
