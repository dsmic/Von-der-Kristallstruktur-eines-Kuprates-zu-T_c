# 18.12.: stripe P=8 other phi branch: hg1616_st8 parameters with t''0 + 0.05 (gap 0.092, ~4 orbitals per spin occupied differently,
# subspace overlap 103/107), same test format (512 x 4, chunk 64, phi_gap 0.03), 240 it from there (like hg1616_D25), then --rho_a --corr.
rm -f pulled
cd /workspace/ahm; source env.sh; export JAX_PLATFORMS=cuda XLA_PYTHON_CLIENT_PREALLOCATE=false VAFQMC_QR=2
H="16 16 107 107 8.0 --tp -0.19 --tpp 0.18 --af 0.1 --f32 --chains 512 --chunk 64 --nsub 4 --sr_eps 0.01 --kl 0.01 --maxstep 1 --ndev 1 --mf 4 --tau 0.5 --burn 200 --every 10 --phi_gap 0.03 --stripe 8 --stripe_dir x"
echo "hg1616_st8B $(date -u)" >> job.log
python -u vafqmc_par.py $H --init hg1616_st8B_start.pkl --lr 0.2 --decay 150 --kl_decay --iters 240 --navg 50 --neval 0 --seed 191 hg1616_st8B > hg1616_st8B.out 2>&1
[ -f hg1616_st8B.json ] && python -u vafqmc_par.py $H --init hg1616_st8B.pkl --iters 0 --neval 320 --rho_a --corr --seed 192 hg1616_st8B_rhoa > hg1616_st8B_rhoa.out 2>&1
date > next_st8B.done
