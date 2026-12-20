#!/usr/bin/env bash
# run_rebuild.sh DRAW ARM: one rebuild, niced, 1 BLAS thread, credentials from the repo's .env.r2.local (never printed)
set -euo pipefail
cd /Users/jiangshengbo/src/Sign-Translator
set -a; source ./.env.r2.local; set +a
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 NUMEXPR_NUM_THREADS=1 TORCH_NUM_THREADS=1
S=/private/tmp/claude-501/s/211360666117/scratchpad/phase3
nice -n 10 ~/.venvs/sign-translator/bin/python $S/scripts/rebuild_a5.py --draw "$1" --arm "$2" > $S/out/log-rebuild-$1-$2.txt 2>&1
