# 18.12.: PRODUCTION 16x16 Hg 107+107 PBC homogeneous, other phi branch (from test state hg1616_D25, E -217.638(111), <s> 0.37):
# 1024 chains x nsub 8 = 8192 samples/it (2048 chains do not fit 12 GB), chunk 64 (1.5x on the 5070), --phi_gap 0.03, lr 0.1, kl 0.005;
# 4 segments x 50 it (navg 25), after each --rho_a eval (1024 x 160 = 163840 samples) -> convergence of E and rho.
rm -f pulled
cd /workspace/ahm; source env.sh; export JAX_PLATFORMS=cuda XLA_PYTHON_CLIENT_PREALLOCATE=false VAFQMC_QR=2
H="16 16 107 107 8.0 --tp -0.19 --tpp 0.18 --af 0.1 --af0 0.3 --f32 --chains 1024 --chunk 64 --nsub 8 --sr_eps 0.01 --maxstep 1 --ndev 1 --mf 4 --tau 0.5 --burn 150 --every 10 --phi_gap 0.03"
prev=hg1616_D25_test.pkl
for s in 1 2 3 4; do
  T=hg1616_prod_s$s
  if [ ! -f $T.json ]; then echo "$T $(date -u)" >> job.log
    python -u vafqmc_par.py $H --init $prev --lr 0.1 --kl 0.005 --iters 50 --navg 25 --neval 0 --seed $((500+s)) $T > $T.out 2>&1; fi
  [ -f $T.json ] || break
  if [ ! -f ${T}_rhoa.json ]; then echo "${T}_rhoa $(date -u)" >> job.log
    python -u vafqmc_par.py $H --init $T.pkl --iters 0 --neval 160 --rho_a --corr --seed $((600+s)) ${T}_rhoa > ${T}_rhoa.out 2>&1; fi
  prev=$T.pkl
done
date > prod.done
