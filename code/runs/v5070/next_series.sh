# --rho_a series of the existing Hg VAFQMC states (after the chunk test)
rm -f pulled
cd /workspace/ahm; source env.sh; export JAX_PLATFORMS=cuda XLA_PYTHON_CLIENT_PREALLOCATE=false VAFQMC_QR=2
E="--f32 --chains 2048 --chunk 64 --nsub 4 --ndev 1 --mf 4 --tau 0.5 --burn 200 --every 10 --iters 0 --neval 320 --rho_a"
H="--tp -0.19 --tpp 0.18"
ra() { local tag=$1; shift; [ -f $tag.json ] && return; echo "$tag $(date -u)" >> job.log; python -u vafqmc_par.py "$@" $tag > $tag.out 2>&1; }
ra ra_s86_hom   8 6 20 20 8.0 $H --apbcx --apbcy $E --init s86_hom.pkl --seed 401
ra ra_s86_noaf  8 6 20 20 8.0 $H --apbcx --apbcy --af_off $E --init s86_noaf.pkl --seed 402
ra ra_mc126_t05 12 6 30 30 8.0 $H --apbcx $E --init mc126_t0.5.pkl --seed 403
ra ra_mc126_t0375 12 6 30 30 8.0 $H --apbcx $E --mf 3 --tau 0.375 --init mc126_t0.375.pkl --seed 404
ra ra_v168_hom  16 8 54 54 8.0 $H --apbcy $E --init v168_hom.pkl --seed 405
date > rho_series.done
