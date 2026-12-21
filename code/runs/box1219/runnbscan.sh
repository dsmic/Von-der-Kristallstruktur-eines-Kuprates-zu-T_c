# 18.12.: does the 12x6 Hg model want d-wave pairing? BCS-state gap Delta0 frozen at 0 / 0.05 / 0.1 / 0.2 (alpha0:4), everything else
# (incl. the propagator d-wave field alpha:5) optimised; mu feedback to <N> = 60 from mu 1.6; guards --phi_gap 0.03 --phi_occ.
# Delta0 = 0: Slater with exactly 60 (closed shell) = canonical check (-62.077(23)).
source ~/anaconda3/etc/profile.d/conda.sh; conda activate NetKet; cd ~/tmp/vafqmc
export JAX_PLATFORMS=cuda XLA_PYTHON_CLIENT_PREALLOCATE=false VAFQMC_QR=2
for D in 0.0 0.05 0.1 0.2; do
  T=nbs_d$D
  python -u vafqmc_par.py 12 6 30 30 8.0 --tp -0.19 --tpp 0.18 --apbcx --nambu --mf 4 --tau 0.5 --mu0 -0.8 --dd0 $D --af0 0.3 --mu 1.6 --n_target 60 --mu_gain 0.02 --f32 --chains 512 --chunk 32 --nsub 4 --sr_eps 0.01 --kl 0.01 --maxstep 1 --burn 100 --every 5 --iters 150 --lr 0.3 --decay 150 --navg 30 --neval 320 --phi_gap 0.03 --phi_occ --freeze alpha0:4 --set alpha0:4=$D --seed 91$RANDOM $T > $T.out 2>&1
done
date > runnbscan.done
sleep 1800; pgrep -f "^python -u vafqmc|^python vafqmc|^python -u nqs" > /dev/null || sudo -n /usr/bin/systemctl poweroff
