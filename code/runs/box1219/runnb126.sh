# 18.12.: first BCS (Nambu) VAFQMC test with fused gradient + mu feedback: 12x6 Hg APBC-x (no k-points on the d-wave nodes),
# BCS start d0 0.1, AF0 0.3, mu0 -0.8 (MF <N> 60.3, BdG gap 0.33), physical mu from 2.0 with feedback to <N> = 60; compare canonical -62.077(23).
source ~/anaconda3/etc/profile.d/conda.sh; conda activate NetKet; cd ~/tmp/vafqmc
export JAX_PLATFORMS=cuda XLA_PYTHON_CLIENT_PREALLOCATE=false VAFQMC_QR=2
python -u vafqmc_par.py 12 6 30 30 8.0 --tp -0.19 --tpp 0.18 --apbcx --nambu --mf 4 --tau 0.5 --mu0 -0.8 --dd0 0.1 --af0 0.3 --mu 2.0 --n_target 60 --mu_gain 0.02 --f32 --chains 512 --chunk 32 --nsub 4 --sr_eps 0.01 --kl 0.01 --maxstep 1 --burn 100 --every 5 --iters 150 --lr 0.3 --decay 150 --navg 30 --neval 160 --phi_gap 0.03 --seed 901 nb126 > nb126.out 2>&1
date > runnb126.done
sleep 1800; pgrep -f "^python -u vafqmc|^python vafqmc|^python -u nqs" > /dev/null || sudo -n /usr/bin/systemctl poweroff
