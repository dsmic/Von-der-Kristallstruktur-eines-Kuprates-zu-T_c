#!/bin/bash
# 19.12.2026 box 1070 Ti: Roth et al. (arXiv:2511.07566) filled stripe on 12x12 PBC, U = 4, t' = 0, 60+60 (delta 1/6):
# charge period 6 / spin period 12 (Roth: lambda_c(s) = 1(2)/delta) -> --stripe 12; canonical VAFQMC (Sorella stripe ansatz).
# Reference Roth HFPS: stripe E/N -1.0700(2), C_p 6.66e-6; SC -1.0751(1). Our projected BCS R1: -1.07811(21).
source ~/anaconda3/etc/profile.d/conda.sh; conda activate NetKet; cd ~/tmp/roth_stripe
export JAX_PLATFORMS=cuda XLA_PYTHON_CLIENT_PREALLOCATE=false VAFQMC_QR=2
H="12 12 60 60 4.0 --af 0.1 --f32 --chains 512 --chunk 64 --nsub 4 --sr_eps 0.01 --kl 0.01 --maxstep 1 --mf 4 --tau 0.5 --burn 200 --every 10 --phi_gap 0.03"
T=rst12
[ -f $T.json ] || python -u vafqmc_par.py $H --stripe 12 --stripe_dir x --stripe_m0 0.5 --stripe_v0 0.2 --lr 0.3 --decay 150 --kl_decay --iters 300 --navg 50 --neval 0 --seed 1219 $T > $T.out 2>&1
[ -f $T.json ] && [ ! -f ${T}_ev.json ] && python -u vafqmc_par.py $H --stripe 12 --stripe_dir x --init $T.pkl --iters 0 --neval 160 --pair --corr --seed 1220 ${T}_ev > ${T}_ev.out 2>&1
date > runstripe.done
sleep 1800; pgrep -f "^python -u vafqmc|^python vafqmc|^python -u nqs|^python -u check" > /dev/null || sudo -n /usr/bin/systemctl poweroff
