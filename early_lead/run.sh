#!/bin/bash
# Run a list of jobs, four at a time. Finished runs are skipped, so you can stop and start again.
#   bash early_lead/run.sh OUTDIR digits|clothing JOBFILE        needs: pip install -e .
set -e
here=$(cd "$(dirname "$0")" && pwd); out=$1
export MNIST_DIR=$(python3 -c "from senet_p.data import download; print(download('$2'))") OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
mkdir -p "$out"; export here out
xargs -P 4 -L 1 bash -c 'mkdir -p "$out/$0"; python3 -W ignore "$here/grow16.py" "$out/$0" "$1"' < "$3"
