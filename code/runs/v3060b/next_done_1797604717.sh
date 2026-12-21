# chunk test (gradient part): 16x16 Hg 107+107, 512 chains x 4, 20 it, every 10 -> s/it = (t20 - t10)/10, for chunk 16/32/64
rm -f pulled
cd /workspace/ahm; source env.sh; export JAX_PLATFORMS=cuda XLA_PYTHON_CLIENT_PREALLOCATE=false VAFQMC_QR=2
for C in 16 32 64; do
  timeout 1500 python -u vafqmc_par.py 16 16 107 107 8.0 --tp -0.19 --tpp 0.18 --af 0.1 --af0 0.3 --f32 --chains 512 --chunk $C --nsub 4 --sr_eps 0.01 --kl 0.01 --maxstep 1 --ndev 1 --mf 4 --tau 0.5 --burn 10 --every 10 --init hg1616_hom.pkl --lr 0.2 --iters 20 --neval 0 --seed 997 chunktest_tmp > chunktest_$C.log 2>&1
  t10=$(grep "^it 10:" chunktest_$C.log | sed 's/.*(\([0-9]*\)s).*/\1/'); t20=$(grep "^it 20:" chunktest_$C.log | sed 's/.*(\([0-9]*\)s).*/\1/')
  echo "chunk $C: it10 ${t10}s it20 ${t20}s -> $(echo "scale=2; ($t20 - $t10)/10" | bc) s/it  $(grep -cE 'Error|RESOURCE' chunktest_$C.log) errors" >> chunkbench.out
  rm -f chunktest_tmp.*
done
date >> chunkbench.out
