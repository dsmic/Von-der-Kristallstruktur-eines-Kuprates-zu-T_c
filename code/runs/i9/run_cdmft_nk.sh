#!/bin/bash
# 25.12.2026 (i9): the eight 16-bath points of run_cdmft.sh again with a fine k grid in the self-consistency loop (NK = 64 instead of 12/16), each from its converged result. Results data/cdmft/*_nk64.json.
cd "$(dirname "$0")/../.."; O=../data/cdmft; export NBK=2 NK=64 ITER=40 MIX=.5
r() { [ -f $O/$4_nk64.json ] || ${PY:-python} cdmft_k.py $1 $2 $3 $O/$4_nk64.json 8 $O/$4.json > $O/$4_nk64.out 2>&1; echo "$4_nk64 $(date +%d.%H:%M) $(tail -1 $O/$4_nk64.out)" >> $O/cdmft.log; }
r -0.3 0.2 0.16 wb_160; r -0.3 0.2 0.125 wb_125; r -0.19 0.18 0.125 hg_125; r -0.2 0 0.125 xu_125; r 0 0 0.125 wa_125; r -0.19 0.18 0.16 hg_160; r -0.2 0 0.16 xu_160; r 0 0 0.16 wa_160; date >> $O/cdmft_nk.done
