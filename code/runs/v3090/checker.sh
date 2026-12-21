#!/bin/bash
# runs next to job3090.sh: float32 vs float64 on identical configurations for the finished 16x8 A=0 states (minutes each)
cd /workspace/ahm; source env.sh; export JAX_PLATFORMS=cuda XLA_PYTHON_CLIENT_PREALLOCATE=false VAFQMC_QR=2
for t in v168_hom v168_st8x; do
  while [ ! -f $t.json ]; do [ -f job3090.done ] && exit 0; sleep 120; done
  python -u check_f32.py $t 512 200 > chk_$t.out 2>&1
done
