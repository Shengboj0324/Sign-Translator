#!/usr/bin/env bash
# W3: convert all 500 D20 clips locally in 4 niced processes (1 BLAS thread each). Reads and writes only W3_DIR.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
W="${W3_DIR:-/private/tmp/claude-501/s/211360666117/scratchpad/w3}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
for s in 0 1 2 3; do
  nice ~/.venvs/sign-translator/bin/python "$HERE/convert.py" $s 4 500 > "$W/out/convert_$s.log" 2>&1 &
done
wait
echo finished > "$W/out/convert_done"
