#!/bin/bash
# 21.12. 11:40 stiffness of stripe vs homogeneous states (all Delta = 0 / ~0, Nambu path, gradient estimator at the base twist, x and y):
# 16x8 base (0,-0.5) (= APBC-y): ys8n half-filled stripe, ys16n filled stripe, yhn homogeneous; 12x12 base (0,0.13): xsn stripe (trained),
# xhn homogeneous. Hint so far (12x12 twisted canonical, current/twist along y): homogeneous 0.0749(8), stripe 0.0450(6).
rm -f pulled
cd /workspace/ahm; source env.sh
export JAX_PLATFORMS=cuda XLA_PYTHON_CLIENT_PREALLOCATE=false VAFQMC_QR=2
TWIST=0,-0.5 STRIPE_DIR=x python can2nambu.py ys16.pkl ys16n.pkl 16 8 112 0.0 > ys16n.txt 2>&1
echo "0 -0.5" | python mu_twists.py yc2n_n.pkl 16 8 112 > mu_y0.txt; read a b MUY g < mu_y0.txt
echo "0 0.13" | python mu_twists.py xc2n_n_12.pkl 12 12 126 > mu_x0.txt; read a b MUX g < mu_x0.txt
RV="--chunk 8 --iters 0 --neval 120 --rho_a --burn 100"
Y="16 8 56 56 8.0 --tp -0.2 --nambu --mf 4 --tau 0.5 --nproj 16 --n0 112 --f32 --chains 512 --nsub 4 --every 10 --tsx 0 --tsy -0.5"
X="12 12 63 63 8.0 --tp -0.2 --nambu --mf 4 --tau 0.5 --nproj 16 --n0 126 --f32 --chains 512 --nsub 4 --every 10 --tsx 0 --tsy 0.13"
run() { T=$1; shift; [ -f $T.json ] || { echo "$T $(date -u)" >> job.log; python -u vafqmc_par.py "$@" $RV --seed 62$RANDOM $T > $T.out 2>&1; }; }
run ys8r  $Y --stripe 8 --stripe_dir x --init ys8n.pkl
run yhr   $Y --init yc2n_n.pkl --set alpha0:3=$MUY
run ys16r $Y --stripe 16 --stripe_dir x --init ys16n.pkl
[ -f xsn.json ] && run xsr $X --stripe 12 --stripe_dir x --init xsn.pkl
run xhr   $X --init xc2n_n_12.pkl --set alpha0:3=$MUX
echo "stripe rho done $(date -u)" >> job.log
