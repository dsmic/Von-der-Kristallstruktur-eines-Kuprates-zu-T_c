#!/bin/bash
# 19.12.2026 box: other phi branch of the 12x12 U=4 filled stripe (rst12 ended at the phi_gap guard, gap 0.032):
# t'0 0.247 -> 0.40 crosses the level crossing at ~0.37 (gap 0.073, occupation overlap 57/60 = 3 orbitals swapped; t''0 0.05 gives the same branch).
source ~/anaconda3/etc/profile.d/conda.sh; conda activate NetKet; cd ~/tmp/roth_stripe
export JAX_PLATFORMS=cuda XLA_PYTHON_CLIENT_PREALLOCATE=false VAFQMC_QR=2
H="12 12 60 60 4.0 --af 0.1 --f32 --chains 512 --chunk 64 --nsub 4 --sr_eps 0.01 --kl 0.01 --maxstep 1 --mf 4 --tau 0.5 --burn 200 --every 10 --phi_gap 0.03 --stripe 12 --stripe_dir x"
T=rst12B
[ -f $T.json ] || python -u vafqmc_par.py $H --init rst12.pkl --set alpha0:0=0.40 --lr 0.3 --decay 150 --kl_decay --iters 300 --navg 50 --neval 0 --seed 1221 $T > $T.out 2>&1
[ -f $T.json ] && [ ! -f ${T}_ev.json ] && python -u vafqmc_par.py $H --init $T.pkl --iters 0 --neval 160 --pair --corr --seed 1222 ${T}_ev > ${T}_ev.out 2>&1
date > runstripeB.done
sleep 600; pgrep -f "^python -u vafqmc|^python vafqmc|^python -u nqs|^python -u check" > /dev/null || sudo -n /usr/bin/systemctl poweroff
