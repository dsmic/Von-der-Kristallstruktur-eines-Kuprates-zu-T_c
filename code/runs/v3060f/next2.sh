#!/bin/bash
# vast RTX 3060 (v3060f), second queue, 25.12.2026: Wang et al. t' -0.3, t'' 0.2 with 24 bath spin orbitals: (1) doping 0.125 again from its result, now with the fine k grid of the loop (NK 64) and nw 480 in the stiffness;
# (2) doping 0.16, where the pairing dies out with 16 bath orbitals, started from (1). Anderson mixing (defaults of cdmft_gpu.py).
cd /workspace/ahm; rm -f pulled; source env.sh; export XLA_PYTHON_CLIENT_PREALLOCATE=false JAX_PLATFORMS=cuda
r() { [ -f $4.json ] && return; for a in 1 2 3; do echo "$4 start $(date +%d.%H:%M)" >> cdmft24.log; python -u cdmft_gpu.py $1 $2 $3 $4.json 8 $5.json >> $4.out 2>&1 < /dev/null; [ -f $4.json ] && break; sleep 20; done; echo "$4 $(date +%d.%H:%M) $(tail -1 $4.out)" >> cdmft24.log; }
r -0.3 0.2 0.125 wb_125_b24f wb_125_b24; r -0.3 0.2 0.16 wb_160_b24 wb_125_b24f; date > cdmft24b.done
