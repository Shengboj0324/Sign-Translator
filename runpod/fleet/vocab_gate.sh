#!/bin/bash
# vocab_gate.sh — the phase-3 vocabulary gate job (scripts/vocab_gate.py; reports/vocab_expansion.md sections 2, 4 and 7): a GPU measurement, not a
# decision read. 16 fresh samples (draw 200) of every labelled candidate (706), every free-fix target without a stored G1, the 200 incumbents and the 26
# letters, each read by recognisers v3d and v2; draw agreement and the letter handshapes from the samples; real ASLLVD train and val letters (never
# test); then gate.json once: the admitted entries (pinned, hashed), the G1 targets, the passing letters and the fingerspelling name list.
# No back-translator is loaded and no composed read is opened (vocab_gate.GuardedStore refuses any round20/ key outside the gate's own inputs).
#
#   SMOKE=1 bash runpod/fleet/vocab_gate.sh        the smoke only: 3 candidates, 3 incumbents, 2 targets, 3 letters, 4 samples, under smoke/<run>/
#   bash runpod/fleet/vocab_gate.sh                the smoke, then the full measurement and gate.json (never a second gate: below)
#
# One NVIDIA L40S (GPU_STRICT=1 GPU="NVIDIA L40S"); it may run beside W5's four pods: $4.36 + $1.09 = $5.45/h, under the $6/h budget.
# Estimated (not measured on a pod): about 1,000 entries x 16 samples on 4 processes at W5's rate (2,892 samples/h) or the report's 17 s per entry:
# 4.7-6 L40S-hours, about $5-7; the smoke about 0.3 h. Worst case (BUDGET_SECONDS, default 9 h, plus a run started just under it): about $11.
# Timeouts: lists and real letters 30 min each; each run shard RUN_TIMEOUT 8 h; verdict 30 min; each upload 10 min; each plus a 60 s kill grace.
# Shards run in parallel; the first failed shard stops the others; a failure uploads the run's work to $D/partial/<run>/ only.
# A rerun never makes a second gate: if a failed run left a complete set of shards in $D/partial/<run>/full/ (lists, real letters, every shard),
# the first such run is finished from them (`recover`) and nothing is measured again; otherwise it measures from the start (same seeds), and
# its gate.json must be byte-identical to any stored gate.json (`compare-gate`), or a void marker is written and the job ends 3. gate.json holds
# no run stamp, so an identical rerun is byte-identical.
# Outputs: $D/runs/<run>/inputs/lists.json, .../shards/run-shard-<s>.json, .../inputs/letters-real.json, then $D/gate.json last (a cut upload
# leaves runs/<run>/ without gate.json). stdout and the uploaded log carry
# counts and status only (no rank, R5, agreement or admitted count). Ends with VOCAB-GATE-DONE <status> (0 done, 1 failed, 2 smoke stopped, 3 void).
[ -f "${R2ENV:-/root/r2env.sh}" ] && source "${R2ENV:-/root/r2env.sh}"
export PATH=${VENV_BIN:-/root/venv/bin}:$PATH
THREADS=${THREADS:-8}
export OMP_NUM_THREADS=$THREADS MKL_NUM_THREADS=$THREADS
cd "${ST_REPO:-/root/work/Sign-Translator}" || { echo "VOCAB-GATE-DONE 1"; exit 1; }
set -uo pipefail
O=acquisition/2026-10-17-v1/youtube-asl-v1
D=$O/round20/vocab-gate
TS=$(date -u +%Y%m%dT%H%M%SZ)
RUN=$TS
W=${WORK:-/root/vocab-gate}
DEV=${DEVICE:-cuda}
G=scripts/vocab_gate.py
EXPECT_GPU=${EXPECT_GPU:-NVIDIA L40S}
BUDGET_SECONDS=${BUDGET_SECONDS:-32400}
STEP_TIMEOUT=${STEP_TIMEOUT:-1800}
RUN_TIMEOUT=${RUN_TIMEOUT:-28800}
UPLOAD_TIMEOUT=${UPLOAD_TIMEOUT:-600}
LOG=$W/vocab_gate.log
STARTED=$(date +%s)
LOGKEY=smoke-$RUN
OUT=$W/out/$RUN

step() {
  "$@" 2>&1 | tee -a "$LOG"
  local codes=("${PIPESTATUS[@]}")
  [ "${codes[0]}" = 0 ] || return "${codes[0]}"
  [ "${codes[1]}" = 0 ] || { echo "ALERT the log could not be written (tee ${codes[1]})"; return 1; }
  return 0
}
alert() { step echo "ALERT $*" || true; }
run() { step timeout -k 60 "$STEP_TIMEOUT" python $G "$@"; }
run_in() { local limit=$1; shift; step timeout -k 60 "$limit" python $G "$@"; }
finish() {
  local status=$?
  trap - EXIT
  if [ "$status" != 0 ] && [ -d "$OUT" ]; then
    timeout -k 60 "$UPLOAD_TIMEOUT" python $G upload --partial --out-dir "$OUT" --prefix "$D/partial/$RUN" || alert "partial upload failed"
  fi
  timeout -k 60 "$UPLOAD_TIMEOUT" python $G upload-log --file "$LOG" --key "$D/logs/$LOGKEY.log" || echo "ALERT log upload failed"
  echo "VOCAB-GATE-DONE $status"
  exit "$status"
}
trap finish EXIT
trap 'exit 143' TERM INT HUP
done_() { exit "$1"; }
mkdir -p "$W/quiet" "$OUT" || done_ 1

GPU_NAME=$(python -c "import torch; print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'none')" 2>/dev/null)
[ "$GPU_NAME" = "$EXPECT_GPU" ] || { alert "this pod's GPU is $GPU_NAME, not $EXPECT_GPU"; done_ 1; }
timeout -k 60 "$STEP_TIMEOUT" uv pip install -q 'transformers==4.57.6' sentencepiece || { alert "transformers install failed"; done_ 1; }

# measure DIR SAMPLES [--smoke]: lists, real letters, 4 parallel shards; every file under DIR
measure() {
  local dir=$1 samples=$2 smoke=() pids=() failed=0 q running ended=" "
  [ "${3:-}" = --smoke ] && smoke=(--smoke)
  mkdir -p "$dir/inputs" "$dir/shards" || return 1
  run lists --output-file "$dir/inputs/lists.json" ${smoke[@]+"${smoke[@]}"} || { alert "lists failed"; return 1; }
  run letters-real --output-file "$dir/inputs/letters-real.json" ${smoke[@]+"${smoke[@]}"} || { alert "real letters failed"; return 1; }
  for s in 0 1 2 3; do
    OMP_NUM_THREADS=$(( THREADS / 4 > 0 ? THREADS / 4 : 1 )) timeout -k 60 "$RUN_TIMEOUT" python $G run --lists "$dir/inputs/lists.json" --shard $s \
      --shards 4 --samples "$samples" --device "$DEV" --output-file "$dir/shards/run-shard-$s.json" > "$W/quiet/run-$s.log" 2>&1 & pids+=($!)
  done
  while :; do
    running=0
    for q in "${pids[@]:-}"; do
      [ -n "$q" ] || continue
      case "$ended" in *" $q "*) continue ;; esac
      if kill -0 "$q" 2>/dev/null; then running=1; continue; fi
      wait "$q" || failed=1; ended="$ended$q "
    done
    if [ $failed = 1 ]; then for q in "${pids[@]:-}"; do [ -n "$q" ] && kill "$q" 2>/dev/null; done; break; fi
    [ $running = 0 ] && break
    sleep 10
    local spent=$(( $(date +%s) - STARTED ))
    [ "$spent" -lt "$BUDGET_SECONDS" ] || { alert "the budget of $BUDGET_SECONDS s is spent"; for q in "${pids[@]:-}"; do kill "$q" 2>/dev/null; done; failed=1; break; }
  done
  wait
  step echo "run shards: exit $failed" || true
  [ $failed = 0 ] || { alert "a run shard failed (its log stays on the pod)"; return 1; }
  return 0
}
# gate DIR: the verdict on DIR's lists, real letters and shards (0 written, 2 void)
gate() {
  local dir=$1
  run verdict --lists "$dir/inputs/lists.json" --letters-real "$dir/inputs/letters-real.json" --shards-dir "$dir/shards" --output-file "$dir/gate.json"
  local code=$?
  [ "$code" = 0 ] || [ "$code" = 2 ] || { alert "verdict failed"; return 1; }
  return "$code"
}

# ---- smoke ------------------------------------------------------------------------------------------------------------------------
measure "$OUT/smoke" 4 --smoke || { alert "smoke failed"; done_ 2; }
gate "$OUT/smoke"
code=$?
[ "$code" = 0 ] || [ "$code" = 2 ] || { alert "smoke failed"; done_ 2; }
run_in "$UPLOAD_TIMEOUT" upload --out-dir "$OUT/smoke" --prefix "$D/smoke/$RUN" || { alert "smoke upload failed"; done_ 2; }
if [ "${SMOKE:-0}" = 1 ]; then
  step echo "SMOKE done"
  done_ 0
fi

# ---- the full measurement -----------------------------------------------------------------------------------------------------------
run preflight --prefix "$D" || { alert "preflight refused (a void marker, or a stray key)"; done_ 1; }
LOGKEY=$RUN
SOURCE_RUN=$RUN
run recover --prefix "$D" --out-dir "$OUT/full" --run-file "$W/recovered-run.txt"
code=$?
if [ "$code" = 0 ]; then
  SOURCE_RUN=$(cat "$W/recovered-run.txt")
  step echo "finishing the failed run $SOURCE_RUN from its stored shards; nothing is measured again"
elif [ "$code" = 4 ]; then
  measure "$OUT/full" 16 || done_ 1
else
  alert "recovery refused"; done_ 1
fi
gate "$OUT/full"
code=$?
[ "$code" = 0 ] || [ "$code" = 2 ] || done_ 1
mkdir -p "$OUT/gate" && mv "$OUT/full/gate.json" "$OUT/gate/gate.json" || done_ 1
run compare-gate --prefix "$D" --gate "$OUT/gate/gate.json" --run "$RUN"
cmp=$?
[ "$cmp" = 3 ] && { alert "this run's gate.json differs from the stored one: the gate is void"; done_ 3; }
[ "$cmp" = 0 ] || [ "$cmp" = 5 ] || { alert "the gate comparison failed"; done_ 1; }
run_in "$UPLOAD_TIMEOUT" upload --resume --out-dir "$OUT/full" --prefix "$D/runs/$SOURCE_RUN" || { alert "upload failed"; done_ 1; }
if [ "$cmp" = 0 ]; then
  run_in "$UPLOAD_TIMEOUT" upload --out-dir "$OUT/gate" --prefix "$D" || { alert "gate.json upload failed"; done_ 1; }
fi
[ "$code" = 2 ] && { alert "gate.json is void: no word is admitted"; done_ 3; }
step echo "gate.json stored"
done_ 0
