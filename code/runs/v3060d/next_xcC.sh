#!/bin/bash
# vast RTX 3060 no. 2, 22.12.2026: replacement for xcB, whose training rejected all 150 steps (staggered field 0.151 of the paired phi closes the
# phi_MF gap without pairing, 0.0000 < guard 0.03; xcB = untrained start). xcC: propagator parameters of the paired state (xcb0), phi parameters of xc.
rm -f pulled
source env.sh; export XLA_PYTHON_CLIENT_PREALLOCATE=false VAFQMC_QR=2 JAX_PLATFORMS=cuda
H="12 12 63 63 8.0 --tp -0.2 --af 0.05 --af0 0.0 --f32 --ndev 1 --chains 512 --chunk 64 --nsub 4 --mf 4 --tau 0.5 --every 10"
O="--sr_eps 0.01 --kl 0.01 --maxstep 0.05 --lr 0.1 --decay 150 --navg 30 --iters 150 --phi_gap 0.03 --burn 200 --neval 0"
N="12 12 63 63 8.0 --tp -0.2 --nambu --mf 4 --tau 0.5 --f32 --ndev 1 --chains 512 --chunk 64 --nsub 4 --iters 0 --burn 100 --neval 160 --mu 0"
s=6900; r() { [ -f $1.json ] || { echo "$1 $(date -u)" >> job.log; T=$1; shift; s=$((s+1)); python -u vafqmc_par.py "$@" --seed $s $T > $T.out 2>&1; }; }
r xcC $H $O --init xcb0.pkl --set alpha0:0=-0.1992,alpha0:1=-0.0014,alpha0:2=0.0637
r xcC_pbc $H --iters 0 --burn 100 --neval 320 --init xcC.pkl
python can2nambu.py xcC.pkl xcCn.pkl 12 12 126 0.0 > xcCn.txt 2>&1; python mu_twists.py xcCn.pkl 12 12 126 < twists.txt > mu_xcC.txt
while read sx sy mu gap; do r xcC_${sx}_${sy} $N --init xcCn.pkl --set alpha0:3=$mu,alpha0:4=0,alpha:5=0 --tsx $sx --tsy $sy; done < mu_xcC.txt
echo "xcC done $(date -u)" >> job.log
