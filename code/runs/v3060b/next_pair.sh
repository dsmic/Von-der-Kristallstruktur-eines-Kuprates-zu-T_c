# 18.12.: d-wave pair correlations P_d(r) (Wick, mixed estimator, --pair) of the new states: is the stiffness rho (0.11-0.12) superfluid?
# 16x16 Hg production (hg1616_prod_s3, rho 0.121), 16x8 branch A, 16x8 branch B; eval only. 16x16: 1024 x 320, 16x8: 2048 x 160.
rm -f pulled
cd /workspace/ahm; source env.sh; export JAX_PLATFORMS=cuda XLA_PYTHON_CLIENT_PREALLOCATE=false VAFQMC_QR=2
E="--f32 --chunk 64 --nsub 4 --ndev 1 --mf 4 --tau 0.5 --burn 200 --every 10 --iters 0 --pair"
H="--tp -0.19 --tpp 0.18"
pr() { local T=$1; shift; [ -f $T.json ] && return; echo "$T $(date -u)" >> job.log; python -u vafqmc_par.py "$@" $T > $T.out 2>&1; }
pr pr_hg1616_prod 16 16 107 107 8.0 $H $E --chains 1024 --neval 320 --init hg1616_prod_s3.pkl --seed 711
pr pr_v168_A      16 8 54 54 8.0 $H --apbcy $E --chains 2048 --neval 160 --init v168_A.pkl --seed 712
pr pr_v168_B      16 8 54 54 8.0 $H --apbcy $E --chains 2048 --neval 160 --init v168_B.pkl --seed 713
date > next_pair.done
