# full training iterations, 512 chains x nsub 4, 16x16 Hg 107+107 (same as the box/3060 tests), 12 it; prints it lines
source env.sh; export JAX_PLATFORMS=cuda XLA_PYTHON_CLIENT_PREALLOCATE=false VAFQMC_QR=2
timeout 1200 python -u vafqmc_par.py 16 16 107 107 8.0 --tp -0.19 --tpp 0.18 --af 0.1 --af0 0.3 --f32 --chains 512 --chunk 16 --nsub 4 --sr_eps 0.01 --kl 0.01 --maxstep 1 --ndev 1 --mf 4 --tau 0.5 --burn 10 --every 1 --init hg1616_hom.pkl --lr 0.2 --iters 12 --neval 0 --seed 998 benchit_tmp 2>&1 | grep -E "^it|burn|Error"
rm -f benchit_tmp.*
