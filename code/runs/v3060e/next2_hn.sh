#!/bin/bash
# vast RTX 3060 (v3060e), second queue, 25.12.2026: the unpaired Hg state hn lost its particle number in the training (<N> 128 instead of 126: mu0 frozen, a level crossed it). hm: again from the same start,
# 4 x 20 iterations, mu0 put back into the gap for 126 electrons after every part; then the energies at the five twists. Evaluation: code/hgpair_ana.py.
cd /workspace/ahm; rm -f pulled; source env.sh; export XLA_PYTHON_CLIENT_PREALLOCATE=false VAFQMC_QR=2 JAX_PLATFORMS=cuda; PY=${PY:-python}; C="12 12 63 63 8.0 --nambu --mf 4 --tau 0.35 --f32 --ndev 1 --chains 512 --nsub 4 --tp -0.19 --tpp 0.18 --mu 0"
r() { local N=$1 cs=$2; shift 2; [ -f $N.json ] && return; for ch in $cs; do echo "$N chunk $ch $(date +%d.%H:%M)" >> hg.log; $PY -u vafqmc_par.py $C "$@" --chunk $ch $N > $N.out 2>&1 < /dev/null; [ -f $N.json ] && break; mv $N.out $N.failed$ch.txt; done; }
m0() { echo "$2 $3" | $PY mu_twists.py $1 12 12 126 | tail -1 | cut -d' ' -f3; }
I=hst_d0.pkl; for k in 1 2 3 4; do m=$(m0 $I 0.438 0.278); [ $k = 4 ] && T=hm || T=hm$k; echo "$T: mu0 $m" >> hg.log
  r $T "32 16 8" --freeze alpha:0,c,alpha:4,alpha:5,alpha0:3,alpha0:4 --sr_eps 0.01 --kl 0.01 --maxstep 0.05 --lr $(python -c "print(round(0.1/(1+20*($k-1)/150),4))") --decay 150 --navg $([ $k = 4 ] && echo 20 || echo 5) --iters 20 --every 5 --burn 60 --neval 0 --phi_gap 0.01 --tsx 0.438 --tsy 0.278 --init $I --set alpha:4=$m,alpha:5=0,alpha0:3=$m,alpha0:4=0 --seed 81$k; I=$T.pkl; done
k=30; for w in "0.438 0.278" "0.375 0.056" "0.344 0.241" "0.333 0.125" "0 0"; do k=$((k + 1)); set -- $w; m=$(m0 hm.pkl $1 $2); r hm_$1_$2 "32 16 8" --iters 0 --burn 60 --neval 40 --init hm.pkl --set alpha:4=$m,alpha:5=0,alpha0:3=$m,alpha0:4=0 --tsx $1 --tsy $2 --seed 64$k; done; date > hm.done
# Why is the paired state so low at the twist (0.375, 0.056)? tw_mirror: mirrored twist, new random numbers (must agree by symmetry); tw_w0: the same residual twist (-0.125, 0.056) without a pair winding,
# i.e. the same supercurrent but other momenta (finite size); tw_half: half the pairing (alpha:5, alpha0:4) at the low twist, tw_halfref: the same at the ordinary twist (0.333, 0.125).
tw() { local N=$1 x=$2 y=$3 s=$4; shift 4; r $N "16 8 4" --nproj 16 --n0 126 --mu_center 0.1 --iters 0 --burn 60 --neval 60 --pair --init hb.pkl --tsx=$x --tsy=$y --seed $s "$@"; }
tw tw_mirror 0.056 0.375 6401; tw tw_w0 -0.125 0.056 6402; tw tw_half 0.375 0.056 6403 --set alpha:5=-0.0704,alpha0:4=0.1003; tw tw_halfref 0.333 0.125 6404 --set alpha:5=-0.0704,alpha0:4=0.1003; date > tw.done
# Fair pairing comparison: paired state without residual supercurrent (twists 0 or 1/2, the pair phase winds by whole turns), unpaired state averaged over twists. fh: Hg (hb), fx: Xu control (tr35); (0, 1/2) = (1/2, 0) by symmetry, Hg (0, 0) = hb_0_0.
tw fh_-0.5_0 -0.5 0 6501; tw fh_-0.5_-0.5 -0.5 -0.5 6502
for w in "0 0 6503" "-0.5 0 6504" "-0.5 -0.5 6505"; do set -- $w; tw fx_$1_$2 $1 $2 $3 --tp -0.2 --tpp 0 --init tr35.pkl; done; date > fair.done
