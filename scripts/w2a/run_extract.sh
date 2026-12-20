#!/bin/bash
# 5 shards, nice, one BLAS thread each
cd ~/src/Sign-Translator || exit 1
set -a; source ./.env.r2.local; set +a
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 GLOG_minloglevel=2 TF_CPP_MIN_LOG_LEVEL=3
S=/private/tmp/claude-501/s/211360666117/scratchpad/w2a
N=${1:-5}
for i in $(seq 0 $((N-1))); do
  nice -n 10 ~/.venvs/sign-translator/bin/python -I $S/scripts/extract_pair.py $i $N > $S/data/log/stdout_$i.txt 2>&1 &
done
wait
