# 18.12.: transverse stiffness of the 16x16 Hg production state: --rho_a --rho_q 1 (q = 2 pi/16), 1024 x 160; free-gas ratio rho_T/D = 0.41
rm -f pulled
cd /workspace/ahm; source env.sh; export JAX_PLATFORMS=cuda XLA_PYTHON_CLIENT_PREALLOCATE=false VAFQMC_QR=2
echo "rq_hg1616_prod $(date -u)" >> job.log
python -u vafqmc_par.py 16 16 107 107 8.0 --tp -0.19 --tpp 0.18 --f32 --chains 1024 --chunk 64 --nsub 4 --ndev 1 --mf 4 --tau 0.5 --burn 200 --every 10 --iters 0 --neval 160 --rho_a --rho_q 1 --init hg1616_prod_s3.pkl --seed 721 rq_hg1616_prod > rq_hg1616_prod.out 2>&1
date > next_rhoq.done
