# Stripes vs homogeneous (Sorella few-parameter ansatz, SR 300 it, tau 0.5 n 4, final eval with N(q), S(q), n_i)
# 8x6 APBC-x+y 20+20 (closed shell gap 0.22 homogeneous): homogeneous vs stripe spin period 8 (lambda 4, rho_l 2/3)
# 12x6 APBC-x 30+30 (homogeneous: mc126_t0.5 -62.045(36)): half-filled lambda 3 (period 6) modulated in x and in y; filled lambda 6 (period 12, x)
source ~/anaconda3/etc/profile.d/conda.sh; conda activate NetKet; cd ~/tmp/vafqmc
export JAX_PLATFORMS=cuda XLA_PYTHON_CLIENT_PREALLOCATE=false VAFQMC_QR=2
O="--tp -0.19 --tpp 0.18 --af 0.1 --af0 0.3 --f32 --chains 2048 --chunk 256 --nsub 4 --sr_eps 0.01 --kl 0.01 --maxstep 1 --ndev 1 --mf 4 --tau 0.5 --lr 0.3 --decay 150 --navg 50 --iters 300 --every 10 --burn 200 --neval 320 --corr"
python vafqmc_par.py 8 6 20 20 8.0 $O --apbcx --apbcy --seed 81 s86_hom > s86_hom.out 2>&1
python vafqmc_par.py 8 6 20 20 8.0 $O --apbcx --apbcy --stripe 8 --seed 82 s86_st8 > s86_st8.out 2>&1
python vafqmc_par.py 12 6 30 30 8.0 $O --apbcx --stripe 6 --stripe_dir x --seed 83 s126_st6x > s126_st6x.out 2>&1
python vafqmc_par.py 12 6 30 30 8.0 $O --apbcx --stripe 6 --stripe_dir y --seed 84 s126_st6y > s126_st6y.out 2>&1
python vafqmc_par.py 12 6 30 30 8.0 $O --apbcx --stripe 12 --stripe_dir x --seed 85 s126_st12x > s126_st12x.out 2>&1
date > runstripe.done
