#!/bin/bash
# vast RTX 3060 no. 2, night 23./24.12.2026: 12x12, 63+63, periodic, Xu hoppings (t' -0.2). tau 0.75 has almost no sign (4x4 values to the power 9: 0.50 at tau 0.5, 5e-4 at 1.0):
# not trained, evaluated with parameters extrapolated from 0.5 and 0.625. Hg hoppings and 8x8: box (run_tau.sh).
rm -f pulled
cd /workspace/ahm; source env.sh; export XLA_PYTHON_CLIENT_PREALLOCATE=false VAFQMC_QR=2 JAX_PLATFORMS=cuda; cd s2; D=..; PY=python; LOG=../job.log; source ./tau_common.sh
X="12 12 63 63 8.0 --tp -0.2"
tr tx025 "$X" ix 3 0.25 250 4 8201; ev tx025 "$X" $D/tx025.pkl 3 0.25 150 8202
tr tx050 "$X" ix 4 0.5 250 4 8203; ev tx050 "$X" $D/tx050.pkl 4 0.5 300 8204
tr tx0625 "$X" ix 5 0.625 220 8 8205; ev tx0625 "$X" $D/tx0625.pkl 5 0.625 500 8206
tr tx0375 "$X" ix 4 0.375 250 4 8207; ev tx0375 "$X" $D/tx0375.pkl 4 0.375 200 8208
[ -f $D/tx0625.pkl ] && $PY extrap_params.py $D/tx050.pkl 0.5 $D/tx0625.pkl 0.625 0.75 6 $D/tx075x.pkl && ev tx075 "$X" $D/tx075x.pkl 6 0.75 600 8209
echo "tau done $(date -u)" >> $LOG
