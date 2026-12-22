#!/bin/bash
# vast RTX 3060 no. 2, 22.12.2026 (runs next_ctl.sh as main job instead of queueing it on v3060c)
# Control for the energy gain of pairing at the Xu point, 12x12 (review F1, 22.12.2026): xb (paired) had 150 more iterations with all parameters than xn (= xc
# converted). Here the unpaired canonical state gets the same 150 iterations with the same optimiser settings (PBC, closed shell), once from xc (xcA) and once
# from the propagator / phi parameters of the paired state xb with the pairing removed (xcB). Then E at PBC and, converted (Delta 0, mu0 in the gap), at the 10 twists.
cd /workspace/ahm
while [ ! -f setup.done ]; do [ -f setup.failed ] && exit 1; sleep 10; done
source env.sh; export XLA_PYTHON_CLIENT_PREALLOCATE=false VAFQMC_QR=2 JAX_PLATFORMS=cuda
H="12 12 63 63 8.0 --tp -0.2 --af 0.05 --af0 0.0 --f32 --ndev 1 --chains 512 --chunk 64 --nsub 4 --mf 4 --tau 0.5 --every 10"
O="--sr_eps 0.01 --kl 0.01 --maxstep 0.05 --lr 0.1 --decay 150 --navg 30 --iters 150 --phi_gap 0.03 --burn 200 --neval 0"
N="12 12 63 63 8.0 --tp -0.2 --nambu --mf 4 --tau 0.5 --f32 --ndev 1 --chains 512 --chunk 64 --nsub 4 --iters 0 --burn 100 --neval 160 --mu 0"
s=6800; r() { [ -f $1.json ] || { echo "$1 $(date -u)" >> job.log; T=$1; shift; s=$((s+1)); python -u vafqmc_par.py "$@" --seed $s $T > $T.out 2>&1; }; }
r xcA $H $O --init xc.pkl; r xcB $H $O --init xcb0.pkl
for v in xc xcA xcB; do r ${v}_pbc $H --iters 0 --burn 100 --neval 320 --init $v.pkl; done
for v in xcA xcB; do
  python can2nambu.py $v.pkl ${v}n.pkl 12 12 126 0.0 > ${v}n.txt 2>&1; python mu_twists.py ${v}n.pkl 12 12 126 < twists.txt > mu_$v.txt
  while read sx sy mu gap; do r ${v}_${sx}_${sy} $N --init ${v}n.pkl --set alpha0:3=$mu,alpha0:4=0,alpha:5=0 --tsx $sx --tsy $sy; done < mu_$v.txt
done
echo "ctl done $(date -u)" >> job.log
exec bash idle20.sh
