#!/usr/bin/env bash
# Runs a W3 script with R2 read credentials (sourced, never printed), 1 BLAS thread, nice. W3 never writes to R2.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
REPO="$(cd "$HERE/../.." && pwd)"
ENV_ROOT="${W3_ENV_ROOT:-$HOME/src/Sign-Translator}"      # the checkout holding .env.r2.local
cd "$ENV_ROOT"
set -a; source ./.env.r2.local; set +a
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export PYTHONPATH="$REPO:$REPO/scripts"
exec nice "$HOME/.venvs/sign-translator/bin/python" "$@"
