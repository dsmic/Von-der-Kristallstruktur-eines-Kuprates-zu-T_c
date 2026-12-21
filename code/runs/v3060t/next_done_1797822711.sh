#!/bin/bash
# v3 17:00: Nq 16 (Nq 8 aliased: U(x)|BCS> centred at N0+6, width to +14 -> centring locked onto N0+16 = 142, E/N -0.49).
# 20.12.2026 15:00 Xu test phase 1, restart via canonical (BCS start was too slow: E/N -0.537 at it 80).
# xc: canonical 12x12 PBC 63+63 (closed shell, gap 0.20), U 8, t' -0.2 (Rende 2026 Pfaffian NQS: E/N -0.74425(1)), + eval with P_d.
# Convert at the training twist (0.222, 0.062) (irreducible wedge, wind 0): xb = projected d-BCS from xc (Delta0 0.02, pairing free, Nq 8,
# mu centering), xn = xc with Delta = 0 (normal, mu0 in the gap of every twist, no further training). Then E, P_d, P_d^vert at 10 twists.
rm -f pulled
cd /workspace/ahm; source env.sh
export JAX_PLATFORMS=cuda XLA_PYTHON_CLIENT_PREALLOCATE=false VAFQMC_QR=2
H="12 12 63 63 8.0 --tp -0.2 --af 0.05 --af0 0.0 --f32 --chains 512 --chunk 64 --nsub 4 --sr_eps 0.01 --kl 0.01 --maxstep 1 --mf 4 --tau 0.5 --burn 200 --every 10 --phi_gap 0.03"
[ -f xc.json ] || { echo "xc $(date -u)" >> job.log; python -u vafqmc_par.py $H --lr 0.3 --decay 150 --kl_decay --iters 300 --navg 50 --neval 0 --seed 4201 xc > xc.out 2>&1; }
[ -f xc.json ] && [ ! -f xc_ev.json ] && { echo "xc_ev $(date -u)" >> job.log; python -u vafqmc_par.py $H --init xc.pkl --iters 0 --neval 120 --pair --seed 4202 xc_ev > xc_ev.out 2>&1; }
[ -f xc.json ] || exit 1
TW="0.222,0.062"
TWIST=$TW python can2nambu.py xc.pkl xc2n_b.pkl 12 12 126 0.02 > xc2n_b.txt 2>&1
TWIST=$TW python can2nambu.py xc.pkl xc2n_n.pkl 12 12 126 0.0 > xc2n_n.txt 2>&1
python mu_twists.py xc2n_n.pkl 12 12 126 < twists.txt > mu_n.txt
C="12 12 63 63 8.0 --tp -0.2 --nambu --mf 4 --tau 0.5 --nproj 16 --n0 126 --f32 --chains 512 --nsub 4 --burn 200 --every 10"
[ -f xb.json ] || { echo "xb $(date -u)" >> job.log; python -u vafqmc_par.py $C --init xc2n_b.pkl --tsx 0.222 --tsy 0.062 --mu_center 0.1 --chunk 16 --sr_eps 0.01 --kl 0.01 --maxstep 0.05 --phi_gap 0.0 --lr 0.1 --decay 150 --navg 30 --iters 150 --neval 0 --seed 4203 xb > xb.out 2>&1; }
EV="--chunk 16 --iters 0 --neval 120 --pair --burn 100"
while read sx sy mu gap; do
  [ ! -f xn_${sx}_${sy}.json ] && { echo "xn_${sx}_${sy} $(date -u)" >> job.log; python -u vafqmc_par.py $C $EV --init xc2n_n.pkl --set alpha0:3=$mu --tsx $sx --tsy $sy --seed 43$RANDOM xn_${sx}_${sy} > xn_${sx}_${sy}.out 2>&1; }
  [ -f xb.json ] && [ ! -f xb_${sx}_${sy}.json ] && { echo "xb_${sx}_${sy} $(date -u)" >> job.log; python -u vafqmc_par.py $C $EV --init xb.pkl --tsx $sx --tsy $sy --seed 42$RANDOM xb_${sx}_${sy} > xb_${sx}_${sy}.out 2>&1; }
done < mu_n.txt
echo "xu done $(date -u)" >> job.log
