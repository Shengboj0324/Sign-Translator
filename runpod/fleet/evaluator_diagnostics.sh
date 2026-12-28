#!/bin/bash
# evaluator_diagnostics.sh — REPORT ONLY (scripts/evaluator_diagnostics.py): two destructive controls on instrument v1, and v1's blank
# decoded at every frame count the meaning pack read used. Nothing trains, decides, reranks or selects; nothing is generated (the controls
# are composed from the meaning pack read's stored word caches by its own engine).
#
#   bash runpod/fleet/evaluator_diagnostics.sh              the smoke (draw 201, 3 sentences, reproduction checked), then the blanks, then the
#                                                           four control draws (201, 209, 217, 225; 200 natural sentences each)
#   SMOKE=1 bash runpod/fleet/evaluator_diagnostics.sh      the smoke only
#
# One L40S (GPU_STRICT=1 GPU="NVIDIA L40S"; the job stops on any other GPU). Every output is write-once under
# round20/evaluator-diagnostics/: smoke/<run>/, started/<run>.json (before the first read of a control draw), blanks.json,
# controls/draw<K>.json, logs/<run>.log. A rerun skips what is stored (blanks, finished draws) and redoes the rest.
# Timeouts: smoke 1 h, blanks 1 h, each draw DRAW_TIMEOUT 2 h, each upload 20 min, each plus a 60 s kill grace; BUDGET_SECONDS (default 5 h)
# is checked before every step. stdout and the log carry counts, reproduction checks and status only.
# Ends with EVALUATOR-DIAGNOSTICS-DONE <status> (0 done, 1 failed, 2 the smoke stopped the job).
[ -f "${R2ENV:-/root/r2env.sh}" ] && source "${R2ENV:-/root/r2env.sh}"
export PATH=${VENV_BIN:-/root/venv/bin}:$PATH
THREADS=${THREADS:-8}
export OMP_NUM_THREADS=$THREADS MKL_NUM_THREADS=$THREADS
cd "${ST_REPO:-/root/work/Sign-Translator}" || { echo "EVALUATOR-DIAGNOSTICS-DONE 1"; exit 1; }
set -uo pipefail
O=acquisition/2026-10-17-v1/youtube-asl-v1
D=$O/round20/evaluator-diagnostics
TS=$(date -u +%Y%m%dT%H%M%SZ)
RUN=$TS
W=${WORK:-/root/evaluator-diagnostics}
DEV=${DEVICE:-cuda}
T=scripts/evaluator_diagnostics.py
DRAWS="201 209 217 225"                       # CONTROL_DRAWS in the script (it refuses any other)
EXPECT_GPU=${EXPECT_GPU:-NVIDIA L40S}
BUDGET_SECONDS=${BUDGET_SECONDS:-18000}
STEP_TIMEOUT=${STEP_TIMEOUT:-1800}
SMOKE_TIMEOUT=${SMOKE_TIMEOUT:-3600}
BLANK_TIMEOUT=${BLANK_TIMEOUT:-3600}
DRAW_TIMEOUT=${DRAW_TIMEOUT:-7200}
UPLOAD_TIMEOUT=${UPLOAD_TIMEOUT:-1200}
MIN_FREE_GB=${MIN_FREE_GB:-20}
LOG=$W/evaluator_diagnostics.log
STARTED=$(date +%s)

step() {
  "$@" 2>&1 | tee -a "$LOG"
  local codes=("${PIPESTATUS[@]}")
  [ "${codes[0]}" = 0 ] || return "${codes[0]}"
  [ "${codes[1]}" = 0 ] || { echo "ALERT the log could not be written (tee ${codes[1]})"; return 1; }
  return 0
}
alert() { step echo "ALERT $*" || true; }
py() { local limit=$1; shift; step timeout -k 60 "$limit" python $T "$@"; }
stored() { timeout -k 60 "$STEP_TIMEOUT" python $T exists --key "$1"; }
upload() { py "$UPLOAD_TIMEOUT" upload --file "$1" --key "$2"; }

guard() {
  local spent=$(( $(date +%s) - STARTED ))
  [ "$spent" -lt "$BUDGET_SECONDS" ] || { alert "the budget of $BUDGET_SECONDS s is spent ($spent s)"; return 1; }
  local free_gb
  free_gb=$(df -Pk "$W" | awk 'NR==2 {print int($4 / 1048576)}')
  [ "${free_gb:-0}" -ge "$MIN_FREE_GB" ] || { alert "$free_gb GB free on $W, under $MIN_FREE_GB"; return 1; }
  return 0
}

finish() {
  local status=$?
  trap - EXIT
  timeout -k 60 "$UPLOAD_TIMEOUT" python $T upload --file "$LOG" --key "$D/logs/$RUN.log" > /dev/null 2>&1 || echo "ALERT log upload failed"
  echo "EVALUATOR-DIAGNOSTICS-DONE $status"
  exit "$status"
}
trap finish EXIT
trap 'exit 143' TERM INT HUP
done_() { exit "$1"; }

mkdir -p "$W/smoke" "$W/out" || done_ 1
touch "$LOG" || done_ 1
guard || done_ 1
gpu=$(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | head -1)
[ "$gpu" = "$EXPECT_GPU" ] || { alert "the GPU is '$gpu', not $EXPECT_GPU: the stored reads were made on $EXPECT_GPU"; done_ 1; }
step echo "run $RUN on $gpu" || done_ 1
timeout -k 60 "$STEP_TIMEOUT" uv pip install -q 'transformers==4.57.6' sentencepiece || { alert "transformers install failed"; done_ 1; }   # the reads' version

# ---- smoke: draw 201, the subset's first 3 sentences: composition checked against the stored cores, windows, frames and wrist readings,
# the controls' structure checked, and v1's normal read against the stored hypotheses (at least 2 of 3 equal) and likelihoods (1e-3) ----
py "$SMOKE_TIMEOUT" controls-run --smoke --output-dir "$W/smoke" --device "$DEV"
code=$?
[ "$code" = 0 ] || { alert "the smoke did not reproduce the stored read or a control check failed (exit $code): nothing else runs"; done_ 2; }
upload "$W/smoke/controls-draw201.json" "$D/smoke/$RUN/controls-draw201.json" || { alert "smoke upload failed"; done_ 2; }
if [ "${SMOKE:-0}" = 1 ]; then
  step echo "SMOKE done"
  done_ 0
fi

py "$STEP_TIMEOUT" start --run "$RUN" --output-file "$W/started.json" || { alert "the start marker refused"; done_ 1; }

# ---- the blank at every frame count (section 1's blank baseline) ----
guard || done_ 1
if stored "$D/blanks.json"; then
  step echo "blanks stored"
else
  py "$BLANK_TIMEOUT" controls-blanks --output-file "$W/blanks.json" --device "$DEV" || { alert "blanks failed"; done_ 1; }
  upload "$W/blanks.json" "$D/blanks.json" || { alert "blanks upload failed"; done_ 1; }
fi

# ---- the control draws ----
failed=0
for k in $DRAWS; do
  guard || done_ 1
  if stored "$D/controls/draw$k.json"; then step echo "draw $k stored"; continue; fi
  if ! py "$DRAW_TIMEOUT" controls-run --draw "$k" --output-dir "$W/out" --device "$DEV"; then
    alert "draw $k failed"; failed=1; continue
  fi
  upload "$W/out/controls-draw$k.json" "$D/controls/draw$k.json" || { alert "draw $k upload failed"; failed=1; }
done
[ "$failed" = 0 ] || done_ 1
step echo "all draws stored"
done_ 0
