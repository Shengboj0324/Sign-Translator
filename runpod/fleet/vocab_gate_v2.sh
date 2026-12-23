#!/bin/bash
# vocab_gate_v2.sh — the vocabulary gate v2 job (scripts/vocab_gate_v2.py; declared rule reports/vocab_gate_v2_rule.md): v1's G1 measurement
# (vocab_gate.run, vocab_gate.target_g1, vocabulary_expansion.GATE; draw 200, 16 samples, v3d and v2) on the stated entries only (must;
# can is excluded: no recogniser label), written once to round20/vocab-gate-v2/. v1's round20/vocab-gate/ is read (gate.json pinned), never written. A GPU measurement, not a
# decision read: no back-translator, no sentence, no composed read (vocab_gate_v2.Store refuses every other round20/ key).
#
#   ENTRIES=must SMOKE=1 bash runpod/fleet/vocab_gate_v2.sh     the smoke only: the entries, 4 samples, under smoke/<run>/
#   ENTRIES=must bash runpod/fleet/vocab_gate_v2.sh             the smoke, then the full measurement and gate.json
#
# ENTRIES is required (no default): the comma-separated entries this run measures, a subset of vocab_gate_v2.ENTRIES (anything else is
# refused). A full run refuses until V2_DECLARED below holds the full commit that declares reports/vocab_gate_v2_rule.md (a reviewed change
# of this file, after the declaring commit), and runs once: the preflight refuses once anything stands under runs/ or partial/<run>/full/.
#
# One NVIDIA L40S (GPU_STRICT=1). Estimated (not measured): 2 entries x 16 samples, one process; v1 took 3.7 h for 963 entries on 4 processes
# (about 55 s per entry per process), so the sampling is minutes and the time is pod setup and two model loads: about 0.5 h, $0.55 at $1.09/h;
# BUDGET_SECONDS (default 1 h) stops the job; worst case about 1.5 h, $1.65.
# Outputs: $D/runs/<run>/inputs/lists.json, .../shards/run-shard-0.json, then $D/gate.json last. A failure uploads the run's work to
# $D/partial/<run>/ only. stdout and the uploaded log carry counts and status only (no rank, R5 or pass count).
# Ends with VOCAB-GATE-V2-DONE <status> (0 done, 1 failed, 2 smoke stopped).
[ -f "${R2ENV:-/root/r2env.sh}" ] && source "${R2ENV:-/root/r2env.sh}"
export PATH=${VENV_BIN:-/root/venv/bin}:$PATH
THREADS=${THREADS:-8}
export OMP_NUM_THREADS=$THREADS MKL_NUM_THREADS=$THREADS
cd "${ST_REPO:-/root/work/Sign-Translator}" || { echo "VOCAB-GATE-V2-DONE 1"; exit 1; }
set -uo pipefail
O=acquisition/2026-10-17-v1/youtube-asl-v1
D=$O/round20/vocab-gate-v2
RUN=$(date -u +%Y%m%dT%H%M%SZ)
V2_DECLARED="d3441b2827eb254ad6ea697f515398f10bb5befe"   # the commit that declares reports/vocab_gate_v2_rule.md
W=${WORK:-/root/vocab-gate-v2}
DEV=${DEVICE:-cuda}
G=scripts/vocab_gate_v2.py
EXPECT_GPU=${EXPECT_GPU:-NVIDIA L40S}
BUDGET_SECONDS=${BUDGET_SECONDS:-3600}
STEP_TIMEOUT=${STEP_TIMEOUT:-1800}
RUN_TIMEOUT=${RUN_TIMEOUT:-2400}
UPLOAD_TIMEOUT=${UPLOAD_TIMEOUT:-600}
LOG=$W/vocab_gate_v2.log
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
budget() { local left=$(( BUDGET_SECONDS - ($(date +%s) - STARTED) )); [ "$left" -gt 60 ] || { alert "the budget of $BUDGET_SECONDS s is spent"; return 1; }; echo "$left"; }
run() { local left; left=$(budget) || return 1; [ "$left" -lt "$STEP_TIMEOUT" ] || left=$STEP_TIMEOUT; step timeout -k 60 "$left" python $G "$@"; }
finish() {
  local status=$?
  trap - EXIT
  if [ "$status" != 0 ] && [ -d "$OUT" ]; then
    timeout -k 60 "$UPLOAD_TIMEOUT" python $G upload --partial --out-dir "$OUT" --prefix "$D/partial/$RUN" || alert "partial upload failed"
  fi
  timeout -k 60 "$UPLOAD_TIMEOUT" python $G upload-log --file "$LOG" --key "$D/logs/$LOGKEY.log" || echo "ALERT log upload failed"
  echo "VOCAB-GATE-V2-DONE $status"
  exit "$status"
}
trap finish EXIT
trap 'exit 143' TERM INT HUP
done_() { exit "$1"; }
mkdir -p "$W/quiet" "$OUT" || done_ 1
[ -n "${ENTRIES:-}" ] || { alert "ENTRIES is required (no default): the stated entries this run measures"; done_ 1; }
step echo "entries $ENTRIES" || done_ 1
[ "${SMOKE:-0}" = 1 ] || [ -n "$V2_DECLARED" ] || { alert "a full run needs V2_DECLARED in this file: the rule is a draft"; done_ 1; }

GPU_NAME=$(python -c "import torch; print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'none')" 2>/dev/null)
[ "$GPU_NAME" = "$EXPECT_GPU" ] || { alert "this pod's GPU is $GPU_NAME, not $EXPECT_GPU"; done_ 1; }
timeout -k 60 "$STEP_TIMEOUT" uv pip install -q 'transformers==4.57.6' sentencepiece || { alert "transformers install failed"; done_ 1; }

# measure DIR SAMPLES [--smoke]: lists and the one shard (v1's own run code), every file under DIR
measure() {
  local dir=$1 samples=$2 smoke=() left
  [ "${3:-}" = --smoke ] && smoke=(--smoke)
  mkdir -p "$dir/inputs" "$dir/shards" || return 1
  run lists --entries "$ENTRIES" --output-file "$dir/inputs/lists.json" ${smoke[@]+"${smoke[@]}"} || { alert "lists failed"; return 1; }
  left=$(budget) || return 1
  [ "$left" -lt "$RUN_TIMEOUT" ] || left=$RUN_TIMEOUT
  timeout -k 60 "$left" python $G run --lists "$dir/inputs/lists.json" --samples "$samples" --device "$DEV" \
    --output-file "$dir/shards/run-shard-0.json" > "$W/quiet/run-$(basename "$dir").log" 2>&1
  local code=$?
  step echo "run shard: exit $code" || true
  [ "$code" = 0 ] || { alert "the run shard failed (its log stays on the pod)"; return 1; }
  local declared=()
  [ -z "${3:-}" ] && declared=(--declared "$V2_DECLARED")
  run verdict --lists "$dir/inputs/lists.json" --shards-dir "$dir/shards" --output-file "$dir/gate.json" ${declared[@]+"${declared[@]}"} \
    || { alert "verdict failed"; return 1; }
  return 0
}

# ---- smoke ------------------------------------------------------------------------------------------------------------------------
measure "$OUT/smoke" 4 --smoke || { alert "smoke failed"; done_ 2; }
run upload --out-dir "$OUT/smoke" --prefix "$D/smoke/$RUN" || { alert "smoke upload failed"; done_ 2; }
if [ "${SMOKE:-0}" = 1 ]; then
  step echo "SMOKE done"
  done_ 0
fi

# ---- the full measurement (once) --------------------------------------------------------------------------------------------------
run preflight --declared "$V2_DECLARED" || { alert "preflight refused (not declared, a full run already started, a void marker, a stray key, or v1 is not the pinned gate)"; done_ 1; }
LOGKEY=$RUN
measure "$OUT/full" 16 || done_ 1
mkdir -p "$OUT/gate" && mv "$OUT/full/gate.json" "$OUT/gate/gate.json" || done_ 1
run upload --out-dir "$OUT/full" --prefix "$D/runs/$RUN" || { alert "upload failed"; done_ 1; }
run upload --out-dir "$OUT/gate" --prefix "$D" || { alert "gate.json upload failed"; done_ 1; }
step echo "gate.json (v2) stored"
done_ 0
