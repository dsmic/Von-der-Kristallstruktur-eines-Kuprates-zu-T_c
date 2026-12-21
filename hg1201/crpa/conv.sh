#!/bin/bash
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"   # project root (from the script location)
# Konvergenz cRPA Hg1201: (A) 150 Bänder, Ecut 3; (B) 110 Bänder, Ecut 4. Keine Symlinks (RESPACK folgt ihnen).
source ~/anaconda3/etc/profile.d/conda.sh; conda activate crpa
R=$ROOT/hg1201/crpa/respack/bin
export OMP_STACKSIZE=64M OPENBLAS_NUM_THREADS=1
set -ex
cd $ROOT/hg1201/crpa/conv_nb150
date
OMP_NUM_THREADS=16 pw.x -inp scf.in > scf.out
grep "Fermi energy" scf.out
python $R/qe2respack.py tmp/hg1201.save > q2r.log 2>&1
OMP_NUM_THREADS=16 $R/calc_wannier < input.in > LOG.wannier
OMP_NUM_THREADS=1 mpirun -np 16 $R/calc_chiqw < input.in > LOG.chiqw 2> chiqw.err
OMP_NUM_THREADS=16 $R/calc_w3d < input.in > LOG.W3d
OMP_NUM_THREADS=16 $R/calc_j3d < input.in > LOG.J3d
touch done; date
cd ../conv_ec4
cp -r ../hg_k8/dir-wfn ../wtest_0.6/dir-wan ../wtest_0.6/dir-model .
OMP_NUM_THREADS=1 mpirun -np 16 $R/calc_chiqw < input.in > LOG.chiqw 2> chiqw.err
OMP_NUM_THREADS=16 $R/calc_w3d < input.in > LOG.W3d
OMP_NUM_THREADS=16 $R/calc_j3d < input.in > LOG.J3d
touch done; date
