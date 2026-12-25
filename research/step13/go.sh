#!/bin/bash
# bash go.sh OUTDIR DATADIR JOBFILE
export MNIST_DIR=$2 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1; H=$(cd "$(dirname "$0")" && pwd)
xargs -P 4 -L 1 bash -c 'mkdir -p '$1'/$0; python3 -W ignore '$H'/grow7.py '$1'/$0 $1' < $3
