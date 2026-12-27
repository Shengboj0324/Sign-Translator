#!/bin/bash
# fingerspelling_l1_v3.sh — instrument L1 v3 (scripts/fingerspelling_l1_v3.py; rule reports/fingerspelling_instrument_rule_v3.md, a DRAFT until
# declared; config configs/fingerspelling/l1_v3_draft.json). A known-span letter reader: v2's positives plus crops and held letters (forced
# alignment by the frozen v2 checkpoint on training clips) and swapped-pipeline negatives (reports/fingerspelling_l1_v3_sets.json).
#
#   FSL3_PHASE=train    FSL3_RUN=<name> FSL3_DECLARED=<sha256> bash runpod/fleet/fingerspelling_l1_v3.sh   split files, smoke, start, align, train
#   FSL3_PHASE=train    FSL3_RUN=<name> FSL3_DECLARED=<sha256> SMOKE=1 bash ...                           split files and smoke only
#   FSL3_PHASE=validate FSL3_RUN=<name> FSL3_DECLARED=<sha256> bash ...                                   preflight, then the declared read (once)
#
# Order, each step stopping the job on failure:
#   1. the v3 rule must be declared, its SHA-256 equal FSL3_DECLARED and its Code digest equal this checkout's (code-digest);
#   2. fetch-split downloads v2's split files from R2 and checks each SHA-256 against the pins;
#   3. smoke on two positive cache files and one shard of each training negative set (CPU, then GPU): every item kind is built;
#   4. the start marker (write-once);
#   5. align: forced alignment of the TRAINING clips by the frozen v2 checkpoint (SHA-pinned), written once;
#   6. train (manifest records rule SHA, code digest, split SHAs, alignment SHA and the negative shards; write-once).
# Validate: preflight (every metadata/SHA check) BEFORE the once-only marker, then the read.
# Pod: one L40S ($1.09/h), launched by run_job_pod.sh. Estimate: smoke 10 min, align 20 min, train <= 5 h budget, validate ~2 h:
# <= 8 h, <= ~$8.7 in all.
# Ends with FINGERSPELLING-L1-V3-DONE <status> (0 done, 1 failed, 2 the smoke stopped the job).
[ -f "${R2ENV:-/root/r2env.sh}" ] && source "${R2ENV:-/root/r2env.sh}"
export PATH=${VENV_BIN:-/root/venv/bin}:$PATH
THREADS=${THREADS:-8}
export OMP_NUM_THREADS=$THREADS MKL_NUM_THREADS=$THREADS OPENBLAS_NUM_THREADS=$THREADS
cd "${ST_REPO:-/root/work/Sign-Translator}" || { echo "FINGERSPELLING-L1-V3-DONE 1"; exit 1; }
set -uo pipefail
P=training-runs/fingerspelling-l1-v3
T=scripts/fingerspelling_l1_v3.py
RULE=reports/fingerspelling_instrument_rule_v3.md
C=${FSL3_CONFIG:-configs/fingerspelling/l1_v3_draft.json}
PHASE=${FSL3_PHASE:-none}
RUN=${FSL3_RUN:-}
DECL=${FSL3_DECLARED:-}
TS=$(date -u +%Y%m%dT%H%M%SZ)
W=${WORK:-/root/fingerspelling-l1-v3}
SPLIT=$W/split
DEV=${DEVICE:-cuda}
EXPECT_GPU=${EXPECT_GPU:-NVIDIA L40S}
STEP_TIMEOUT=${STEP_TIMEOUT:-1800}
ALIGN_TIMEOUT=${ALIGN_TIMEOUT:-3600}
TRAIN_TIMEOUT=${TRAIN_TIMEOUT:-23400}
VALIDATE_TIMEOUT=${VALIDATE_TIMEOUT:-12600}
UPLOAD_TIMEOUT=${UPLOAD_TIMEOUT:-1200}
LOG=$W/fingerspelling_l1_v3.log
LOGKEY=$P/logs/${PHASE}-${RUN:-x}-$TS.log

step() {
  "$@" 2>&1 | tee -a "$LOG"
  local codes=("${PIPESTATUS[@]}")
  [ "${codes[0]}" = 0 ] || return "${codes[0]}"
  [ "${codes[1]}" = 0 ] || { echo "ALERT the log could not be written (tee ${codes[1]})"; return 1; }
  return 0
}
alert() { step echo "ALERT $*" || true; }
run_in() { local limit=$1; shift; step timeout -k 60 "$limit" python $T "$@"; }
finish() {
  local status=$?
  trap - EXIT
  timeout -k 60 "$UPLOAD_TIMEOUT" python scripts/fingerspelling_l1.py upload-log --file "$LOG" --key "$LOGKEY" || echo "ALERT log upload failed"
  echo "FINGERSPELLING-L1-V3-DONE $status"
  exit "$status"
}
done_() { exit "$1"; }

mkdir -p "$W" "$SPLIT" || { echo "FINGERSPELLING-L1-V3-DONE 1"; exit 1; }
: > "$LOG"
trap finish EXIT
trap 'exit 143' TERM INT HUP

case "$RUN" in ''|*[!A-Za-z0-9._-]*) alert "FSL3_RUN must be set (letters, digits, . _ -)"; done_ 1 ;; esac
case $PHASE in train|validate) ;; *) alert "FSL3_PHASE must be train or validate"; done_ 1 ;; esac
[ -n "$DECL" ] || { alert "FSL3_DECLARED is not set: nothing runs without the declared v3 rule's SHA-256"; done_ 1; }
got=$(sha256sum "$RULE" | cut -d' ' -f1)
[ "$got" = "$DECL" ] || { alert "the v3 rule's SHA-256 $got differs from FSL3_DECLARED"; done_ 1; }
grep -q "Status: DECLARED" "$RULE" || { alert "the v3 rule is not declared"; done_ 1; }
digest=$(python $T code-digest) || { alert "code digest failed"; done_ 1; }
grep -q "Code digest: \`$digest\`" "$RULE" || { alert "this checkout's code digest $digest is not the declared one"; done_ 1; }

gpu=$(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | head -1)
[ "$gpu" = "$EXPECT_GPU" ] || { alert "GPU is '$gpu', expected '$EXPECT_GPU'"; done_ 1; }
step timeout -k 60 "$STEP_TIMEOUT" uv pip install -q 'pyarrow==27.0.0' 'protobuf==7.37.1' || { alert "pyarrow/protobuf install failed"; done_ 1; }

run_in "$STEP_TIMEOUT" fetch-split --out-dir "$SPLIT" || { alert "split files missing or not the pinned ones"; done_ 1; }

if [ "$PHASE" = validate ]; then
  run_in "$STEP_TIMEOUT" preflight --config "$C" --run "$RUN" --declared-sha "$DECL" --split-dir "$SPLIT" \
    || { alert "preflight failed: nothing read"; done_ 1; }
  run_in "$VALIDATE_TIMEOUT" validate --config "$C" --run "$RUN" --declared-sha "$DECL" --split-dir "$SPLIT" --device "$DEV" \
    --out-dir "$W/validate-$TS" || { alert "validate failed"; done_ 1; }
  done_ 0
fi

run_in "$STEP_TIMEOUT" smoke --config "$C" --split-dir "$SPLIT" --device cpu || { alert "smoke (cpu) failed"; done_ 2; }
run_in "$STEP_TIMEOUT" smoke --config "$C" --split-dir "$SPLIT" --device "$DEV" || { alert "smoke ($DEV) failed"; done_ 2; }
if [ "${SMOKE:-0}" = 1 ]; then
  step echo "SMOKE done"
  done_ 0
fi

run_in "$STEP_TIMEOUT" start --config "$C" --run "$RUN" --declared-sha "$DECL" || { alert "the start marker refused"; done_ 1; }
run_in "$ALIGN_TIMEOUT" align --config "$C" --run "$RUN" --declared-sha "$DECL" --split-dir "$SPLIT" --device "$DEV" \
  || { alert "align failed"; done_ 1; }
run_in "$TRAIN_TIMEOUT" train --config "$C" --run "$RUN" --declared-sha "$DECL" --split-dir "$SPLIT" --device "$DEV" \
  --out-dir "$W/out-$RUN" || { alert "train failed (stored checkpoints are kept)"; done_ 1; }
step echo "run $RUN trained"
done_ 0
