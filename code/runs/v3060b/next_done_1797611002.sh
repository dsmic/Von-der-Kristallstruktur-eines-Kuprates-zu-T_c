# 18.12.: stripe start P=8 (moved from the 5070 queue), same test format as hg1616_hom3/st16 (512 x 4, phi_gap 0.03), chunk 64 (10 % faster)
rm -f pulled
cd /workspace/ahm; source env.sh; export JAX_PLATFORMS=cuda XLA_PYTHON_CLIENT_PREALLOCATE=false VAFQMC_QR=2
H="16 16 107 107 8.0 --tp -0.19 --tpp 0.18 --af 0.1 --f32 --chains 512 --chunk 64 --nsub 4 --sr_eps 0.01 --kl 0.01 --maxstep 1 --ndev 1 --mf 4 --tau 0.5 --burn 200 --every 10 --phi_gap 0.03"
echo "hg1616_st8 $(date -u)" >> job.log
python -u vafqmc_par.py $H --stripe 8 --stripe_dir x --stripe_m0 0.5 --stripe_v0 0.2 --lr 0.3 --decay 150 --kl_decay --iters 300 --navg 50 --neval 0 --seed 178 hg1616_st8 > hg1616_st8.out 2>&1
[ -f hg1616_st8.json ] && python -u vafqmc_par.py $H --stripe 8 --stripe_dir x --init hg1616_st8.pkl --iters 0 --neval 320 --rho_a --corr --seed 188 hg1616_st8_rhoa > hg1616_st8_rhoa.out 2>&1
date > next_st8.done
