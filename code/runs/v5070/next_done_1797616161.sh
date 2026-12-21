# 18.12.: replaces segments 3-eval/4 of next_prod.sh (user: after segment 3 switch to a long evaluation):
# wait for hg1616_prod_s3 training, then --rho_a --corr eval with 1024 chains x 640 = 655360 samples.
rm -f pulled
cd /workspace/ahm; source env.sh; export JAX_PLATFORMS=cuda XLA_PYTHON_CLIENT_PREALLOCATE=false VAFQMC_QR=2
while pgrep -f "^python -u vafqmc_par.py .* hg1616_prod_s3$" > /dev/null; do sleep 30; done
H="16 16 107 107 8.0 --tp -0.19 --tpp 0.18 --af 0.1 --af0 0.3 --f32 --chains 1024 --chunk 64 --nsub 8 --sr_eps 0.01 --maxstep 1 --ndev 1 --mf 4 --tau 0.5 --burn 150 --every 10 --phi_gap 0.03"
[ -f hg1616_prod_s3.json ] && { echo "hg1616_prod_final $(date -u)" >> job.log; python -u vafqmc_par.py $H --init hg1616_prod_s3.pkl --iters 0 --neval 640 --rho_a --corr --seed 699 hg1616_prod_final > hg1616_prod_final.out 2>&1; }
date > prod.done
