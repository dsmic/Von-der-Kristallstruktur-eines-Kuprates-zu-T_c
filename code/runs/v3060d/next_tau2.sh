#!/bin/bash
# vast RTX 3060 no. 2, 24.12.2026: more samples for the 12x12 Xu states of next_tau.sh at tau 0.375 and 0.5 (--flipavg against outliers at the periodic boundary); tau 0.625 and 0.75 dropped (sign 0.03 in the training)
rm -f pulled
cd /workspace/ahm; source env.sh; export XLA_PYTHON_CLIENT_PREALLOCATE=false VAFQMC_QR=2 JAX_PLATFORMS=cuda; cd s2; D=..; PY=python; LOG=../job.log; source ./tau_common.sh
X="12 12 63 63 8.0 --tp -0.2"
ev tx050b "$X --flipavg" $D/tx050.pkl 4 0.5 500 8214
ev tx0375b "$X --flipavg" $D/tx0375.pkl 4 0.375 400 8216
echo "tau2 done $(date -u)" >> $LOG
