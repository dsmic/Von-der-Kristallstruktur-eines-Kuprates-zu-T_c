#!/bin/bash
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"   # project root (from the script location)
# Ecut-Konvergenz cRPA Hg1201 mit 150 Bändern: Ecut 6, dann 5 (Ecut 3/150 = conv_nb150). Keine Symlinks.
source ~/anaconda3/etc/profile.d/conda.sh; conda activate crpa
R=$ROOT/hg1201/crpa/respack/bin
export OMP_STACKSIZE=64M OPENBLAS_NUM_THREADS=1
set -ex
for E in 6 5; do
  D=$ROOT/hg1201/crpa/conv_ec${E}_nb150
  mkdir -p $D; cd $D
  cp -r ../conv_nb150/dir-wfn ../conv_nb150/dir-wan ../conv_nb150/dir-model .
  sed "s/Ecut_for_eps=3.0d0/Ecut_for_eps=${E}.0d0/" ../conv_nb150/input.in > input.in
  grep Ecut_for_eps input.in
  date
  OMP_NUM_THREADS=1 mpirun -np 16 $R/calc_chiqw < input.in > LOG.chiqw 2> chiqw.err
  OMP_NUM_THREADS=16 $R/calc_w3d < input.in > LOG.W3d
  OMP_NUM_THREADS=16 $R/calc_j3d < input.in > LOG.J3d
  touch done; date
done
