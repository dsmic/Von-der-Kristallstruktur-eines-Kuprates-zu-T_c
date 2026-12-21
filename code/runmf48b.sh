# Sorella few-parameter ansatz, phi free (4x8 14+14 is an open shell), tau series n = 1..4 layers; SR + KL trust region
source ~/anaconda3/etc/profile.d/conda.sh; conda activate NetKet; cd ~/tmp/vafqmc
export JAX_PLATFORMS=cuda XLA_PYTHON_CLIENT_PREALLOCATE=false VAFQMC_QR=2
for tn in "0.5 3" "0.25 1" "0.375 2" "0.625 4"; do set -- $tn
python vafqmc_par.py 4 8 14 14 8.0 mf48_t$1 --ndev 1 --mf $2 --phifree --tau $1 --af 0.1 --af0 0.3 --f32 --chains 4096 --chunk 512 --nsub 8 --lr 0.2 --sr_eps 0.01 --kl 0.01 --maxstep 1 --iters 150 --every 10 --burn 200 --seed 8$2 --neval 640 > mf48_t$1.out 2>&1
done; date > runmf48.done
