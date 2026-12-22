#!/bin/bash
# vast RTX 3060 no. 2, 22.12.2026: replacement for xcB, whose training rejected all 150 steps (staggered field 0.151 of the paired phi closes the
# phi_MF gap without pairing, 0.0000 < guard 0.03; xcB = untrained start). xcC: propagator parameters of the paired state (xcb0), phi parameters of xc.
rm -f pulled
source env.sh; export XLA_PYTHON_CLIENT_PREALLOCATE=false VAFQMC_QR=2 JAX_PLATFORMS=cuda
H="12 12 63 63 8.0 --tp -0.2 --af 0.05 --af0 0.0 --f32 --ndev 1 --chains 512 --chunk 64 --nsub 4 --mf 4 --tau 0.5 --every 10"
O="--sr_eps 0.01 --kl 0.01 --maxstep 0.05 --lr 0.1 --decay 150 --navg 30 --iters 150 --phi_gap 0.03 --burn 200 --neval 0"
N="12 12 63 63 8.0 --tp -0.2 --nambu --mf 4 --tau 0.5 --f32 --ndev 1 --chains 512 --chunk 64 --nsub 4 --iters 0 --burn 100 --neval 160 --mu 0"
s=6900; r() { [ -f $1.json ] || { echo "$1 $(date -u)" >> job.log; T=$1; shift; s=$((s+1)); python -u vafqmc_par.py "$@" --seed $s $T > $T.out 2>&1; }; }
# first: local and transverse stiffness of the further trained unpaired state xcA at the 4 twists of the earlier unpaired runs (xnr_*, trained less)
for t in 0.25_0.167 0.333_0.125 0.375_0.056 0.222_0.062; do
  sx=${t%_*}; sy=${t#*_}; mu=$(grep "^$sx $sy " mu_xcA.txt | cut -d" " -f3)
  r xcAr_$t ${N/--neval 160/--neval 120} --chunk 8 --rho_a --rho_q 1 --init xcAn.pkl --set alpha0:3=$mu,alpha0:4=0,alpha:5=0 --tsx $sx --tsy $sy
done
r xcC $H $O --init xcb0.pkl --set alpha0:0=-0.1992,alpha0:1=-0.0014,alpha0:2=0.0637
r xcC_pbc $H --iters 0 --burn 100 --neval 320 --init xcC.pkl
python can2nambu.py xcC.pkl xcCn.pkl 12 12 126 0.0 > xcCn.txt 2>&1; python mu_twists.py xcCn.pkl 12 12 126 < twists.txt > mu_xcC.txt
while read sx sy mu gap; do r xcC_${sx}_${sy} $N --init xcCn.pkl --set alpha0:3=$mu,alpha0:4=0,alpha:5=0 --tsx $sx --tsy $sy; done < mu_xcC.txt
echo "xcC done $(date -u)" >> job.log
# then a part of the 24x8 stiffness measurement (see code/runs/v3060c/next_rho248.sh): round 2 and half of round 4; 'touch no248' skips it
[ -f no248 ] && exit 0
C="24 8 84 84 8.0 --tp -0.2 --nambu --mf 4 --tau 0.5 --f32 --ndev 1 --chains 512 --nsub 4 --iters 0 --burn 100 --rho_a --rho_q 1 --rho_dir y --nproj 16 --n0 168 --neval 120 --mu_center 0.1 --init xb.pkl"
s=7100; q() { T=el_24x8_$1_$2_$3; s=$((s+1)); [ -f no248 ] && return; [ -f $T.json ] && return
  for ch in 4 2; do echo "$T chunk $ch $(date -u)" >> job.log; python -u vafqmc_par_s.py $C --tsx=$1 --tsy=$2 --chunk $ch --seed $s $T > $T.out 2>&1; [ -f $T.json ] && return; mv $T.out $T.failed$ch.txt; done; }
q 0 0 2; q -0.5 -0.5 2; q -0.5 0 2; q 0 -0.5 2; q -0.5 0 4; q 0 -0.5 4
echo "rho248 part done $(date -u)" >> job.log
