# tau extrapolation 4x8 14+14 U=8 (HFDS -24.426): optimised at fixed dtau 0.125, AF start, Adam 400 it, eval 2.6e6 samples
# our tau (per side) = Sorella tau/2. GPU float32 + CholeskyQR every 2 layers.
source ~/anaconda3/etc/profile.d/conda.sh; conda activate NetKet; cd ~/tmp/vafqmc
export JAX_PLATFORMS=cuda XLA_PYTHON_CLIENT_PREALLOCATE=false VAFQMC_QR=2
for tl in "0.5 4" "0.625 5"; do set -- $tl
python vafqmc_par.py 4 8 14 14 8.0 tz48_t$1 --ndev 1 --L $2 --tau $1 --af 0.5 --f32 --chains 4096 --chunk 512 --nsub 8 --adam --lr 1e-3 --maxstep 10 --iters 400 --every 20 --burn 200 --seed 7$2 --neval 640 > tz48_t$1.out 2>&1
done; date > runtau48.done
