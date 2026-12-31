#!/bin/bash
# word_bank.sh — one GPU pod: the continuous-signing word bank (scripts/word_bank.py; docs/research/two_week_build_plan.md, Track 2).
# The pipeline selector (recogniser v3d, never an instrument) spots each caption's words in How2Sign train c02/c04 one-camera states and a YouTube-ASL
# train subset, at the gate the ASLLRP validation chose under reports/word_bank_gate_rule.md. Two-camera states are never spotted: each clip's
# one-camera spans are carried onto its two-camera clip (same clock, checked). Spans are exemplars; durations come from ASLLRP gloss timings.
# Nothing trains; no instrument is loaded; no How2Sign val, test or c00 record is selected.
#
#   SMOKE=1 EXPECT_CODE_SHA=<code-digest> GATE_SHA=<sha> bash runpod/fleet/word_bank.sh    the smoke only: 8 c02 clips (spotted one-camera, carried two-camera) and 8 YouTube clips
#   EXPECT_CODE_SHA=<code-digest> GATE_SHA=<sha> bash runpod/fleet/word_bank.sh            the smoke, then the bank
#
# Request ONE NVIDIA L40S (`inputs` refuses any other type or count). EXPECT_CODE_SHA is `python scripts/word_bank.py code-digest` of the frozen bundle
# the pod was given: a bundle whose code differs refuses to run. GATE_SHA pins the validation report ($D/validation/asllrp-v1.json) whose chosen gate
# the bank uses; a report that chose no gate, was not chosen under the declared rule, or found the bank VOID stops the job.
# The merge applies reports/word_bank_bank_rule.md: How2Sign or YouTube whose own other-sentence control ratio exceeds 1/4 is void and excluded;
# both void gives verdict.json complete=false, void=true. Captions that are How2Sign validation-pool texts (D20, C20, rater draw) are dropped. BUDGET_SECONDS (default 4 h) is checked before every shard.
# Outputs are write-once under $D: plan.json, shards/, bank.jsonl, index.json and, last, verdict.json (its presence means the bank is complete).
# A failure uploads the work so far to $D/partial/<UTC>/. Logs carry counts only (clips, records, failures, seconds). Ends with WORD-BANK-DONE <status>
# (0 done, 1 failed, 2 the smoke stopped the job).
[ -f "${R2ENV:-/root/r2env.sh}" ] && source "${R2ENV:-/root/r2env.sh}"
export PATH=${VENV_BIN:-/root/venv/bin}:$PATH
THREADS=${THREADS:-4}
export OMP_NUM_THREADS=$THREADS MKL_NUM_THREADS=$THREADS OPENBLAS_NUM_THREADS=$THREADS
cd "${ST_REPO:-/root/work/Sign-Translator}" || { echo "WORD-BANK-DONE 1"; exit 1; }
set -uo pipefail
O=acquisition/2026-10-17-v1/youtube-asl-v1
D=$O/round20/word-bank
TS=$(date -u +%Y%m%dT%H%M%SZ)
W=${WORK:-/root/word-bank}
T=scripts/word_bank.py
DEV=${DEVICE:-cuda}
EXPECT_GPU=${EXPECT_GPU:-NVIDIA L40S}
SHARDS=${SHARDS:-16}
WORKERS=${WORKERS:-12}
YOUTUBE=${YOUTUBE:-20000}
PER_CHANNEL=${PER_CHANNEL:-60}
GATE_KEY=${GATE_KEY:-$D/validation/asllrp-v1.json}
BUDGET_SECONDS=${BUDGET_SECONDS:-14400}
STEP_TIMEOUT=${STEP_TIMEOUT:-3600}
MIN_FREE_GB=${MIN_FREE_GB:-20}
LOG=$W/word_bank.log
STARTED=$(date +%s)

step() {
  "$@" 2>&1 | tee -a "$LOG"
  local codes=("${PIPESTATUS[@]}")
  [ "${codes[0]}" = 0 ] || return "${codes[0]}"
  [ "${codes[1]}" = 0 ] || { echo "ALERT the log could not be written (tee ${codes[1]})"; return 1; }
  return 0
}
alert() { step echo "ALERT $*" || true; }
# a step's timeout is STEP_TIMEOUT capped at what is left of BUDGET_SECONDS; none starts once the budget is spent
run() {
  local left=$(( BUDGET_SECONDS - ($(date +%s) - STARTED) ))
  [ "$left" -gt 0 ] || { alert "the budget of $BUDGET_SECONDS s is spent"; return 1; }
  step timeout -k 60 "$(( left < STEP_TIMEOUT ? left : STEP_TIMEOUT ))" python $T "$@"
}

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
  if [ "$status" != 0 ] && [ -d "$W/out" ]; then
    timeout -k 60 "$STEP_TIMEOUT" python $T upload --partial --out-dir "$W/out" --prefix "$D/partial/$TS" || alert "partial upload failed"
  fi
  timeout -k 60 "$STEP_TIMEOUT" python $T upload-log --file "$LOG" --key "$D/logs/$TS.log" || echo "ALERT log upload failed"
  echo "WORD-BANK-DONE $status"
  exit "$status"
}
trap finish EXIT
trap 'exit 143' TERM INT HUP
done_() { exit "$1"; }

# every shard of a plan, then merge; $1 the plan, $2 the output directory, $3 the shard count
bank() {
  local plan=$1 out=$2 shards=$3 s
  for (( s = 0; s < shards; s++ )); do
    guard || return 1
    run run --plan "$plan" --shard "$s" --shards "$shards" --out-dir "$out/shards" --gate-file "$W/gate.json" --gate-sha256 "$GATE_SHA" \
      --device "$DEV" --workers "$WORKERS" --cache-dir "$W/cache" || { alert "shard $s failed"; return 1; }
  done
  cmp -s "$plan" "$out/plan.json" || cp "$plan" "$out/plan.json" || return 1
  run merge --plan "$plan" --out-dir "$out/shards" --dest "$out" --shards "$shards" || { alert "merge failed"; return 1; }
  return 0
}

mkdir -p "$W/out" "$W/cache" || done_ 1
[[ ${EXPECT_CODE_SHA:-} =~ ^[0-9a-f]{64}$ ]] || { alert "EXPECT_CODE_SHA (the frozen bundle's code digest, 64 hex) is required"; done_ 1; }
[[ ${GATE_SHA:-} =~ ^[0-9a-f]{64}$ ]] || { alert "GATE_SHA (the validation report's SHA-256, 64 hex) is required"; done_ 1; }
guard || done_ 1
run inputs --expect-gpu "${EXPECT_GPU// /_}" --expect-code-sha "$EXPECT_CODE_SHA" --cache-dir "$W/cache" || { alert "the GPU, the code or the pins do not hold"; done_ 1; }
run fetch --key "$GATE_KEY" --sha256 "$GATE_SHA" --out "$W/gate.json" || { alert "the gate report is not the pinned one"; done_ 1; }
run preflight --final-key "$D/verdict.json" || { alert "the bank exists: write-once"; done_ 1; }

# ---- smoke: 8 c02 clips on both paths and 8 YouTube clips, the whole chain ---------------------------------------------------------------------
S=$W/out/smoke-$TS
run plan --smoke 8 --out "$S/plan.json" || { alert "smoke plan failed"; done_ 2; }
bank "$S/plan.json" "$S" 1 || { alert "smoke bank failed"; done_ 2; }
run upload --out-dir "$S" --prefix "$D/smoke/$TS" || { alert "smoke upload failed"; done_ 2; }
rm -rf "$S"
if [ "${SMOKE:-0}" = 1 ]; then
  step echo "SMOKE done"
  done_ 0
fi

# ---- the bank ------------------------------------------------------------------------------------------------------------------------------------
R=$W/out/bank
run plan --youtube "$YOUTUBE" --per-channel "$PER_CHANNEL" --out "$W/plan.json" || { alert "plan failed"; done_ 1; }
bank "$W/plan.json" "$R" "$SHARDS" || done_ 1
run upload --out-dir "$R" --prefix "$D" || { alert "upload failed"; done_ 1; }
step echo "spent $(( $(date +%s) - STARTED )) s of $BUDGET_SECONDS"
done_ 0
