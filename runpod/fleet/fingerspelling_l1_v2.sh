#!/bin/bash
# fingerspelling_l1_v2.sh — instrument L1 v2 (scripts/fingerspelling_l1_v2.py; rule reports/fingerspelling_instrument_rule_v2.md, a DRAFT until
# declared; config configs/fingerspelling/l1_v2_draft.json = Route A, l1_v2b_draft.json = Route B). One stage of training (no word-crop stage).
#
#   FSL2_PHASE=train    FSL2_RUN=<name> FSL2_DECLARED=<sha256> bash runpod/fleet/fingerspelling_l1_v2.sh   split files, smoke, start, train
#   FSL2_PHASE=train    FSL2_RUN=<name> FSL2_DECLARED=<sha256> SMOKE=1 bash ...                           split files and smoke only
#   FSL2_PHASE=validate FSL2_RUN=<name> FSL2_DECLARED=<sha256> bash ...                                   the declared read (once)
#
# Order, each step stopping the job on failure:
#   1. the v2 rule must be declared and its SHA-256 equal FSL2_DECLARED, and its Code digest equal this checkout's (checked by every
#      phase-changing command; checked first here with code-digest);
#   2. Route A: fetch-split downloads the split files from R2 and checks each SHA-256 against the pins in fingerspelling_l1_v2.py;
#   3. smoke on two aslfs2023 cache files (CPU, then GPU), with the fetched split files;
#   4. the start marker (write-once; records rule SHA, code digest, config SHA);
#   5. train (records the split SHAs, rule SHA and code digest in the manifest; write-once under training-runs/fingerspelling-l1-v2/).
# Pod: one L40S, launched by run_job_pod.sh (repo at $ST_REPO, r2env sourced, venv on PATH). Cost (estimate, $1.09/h): smoke 10 min,
# train <= 5 h budget, validate ~1.5 h (FLEURS 7.3 h of signing read windowed): <= 7 h, <= ~$7.6 in all.
# Ends with FINGERSPELLING-L1-V2-DONE <status> (0 done, 1 failed, 2 the smoke stopped the job).
[ -f "${R2ENV:-/root/r2env.sh}" ] && source "${R2ENV:-/root/r2env.sh}"
export PATH=${VENV_BIN:-/root/venv/bin}:$PATH
THREADS=${THREADS:-8}
export OMP_NUM_THREADS=$THREADS MKL_NUM_THREADS=$THREADS OPENBLAS_NUM_THREADS=$THREADS
cd "${ST_REPO:-/root/work/Sign-Translator}" || { echo "FINGERSPELLING-L1-V2-DONE 1"; exit 1; }
set -uo pipefail
P=training-runs/fingerspelling-l1-v2
T=scripts/fingerspelling_l1_v2.py
C=${FSL2_CONFIG:-configs/fingerspelling/l1_v2_draft.json}
PHASE=${FSL2_PHASE:-none}
RUN=${FSL2_RUN:-}
DECL=${FSL2_DECLARED:-}
TS=$(date -u +%Y%m%dT%H%M%SZ)
W=${WORK:-/root/fingerspelling-l1-v2}
SPLIT=$W/split
DEV=${DEVICE:-cuda}
EXPECT_GPU=${EXPECT_GPU:-NVIDIA L40S}
STEP_TIMEOUT=${STEP_TIMEOUT:-1800}
TRAIN_TIMEOUT=${TRAIN_TIMEOUT:-23400}
VALIDATE_TIMEOUT=${VALIDATE_TIMEOUT:-10800}
UPLOAD_TIMEOUT=${UPLOAD_TIMEOUT:-1200}
LOG=$W/fingerspelling_l1_v2.log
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
  echo "FINGERSPELLING-L1-V2-DONE $status"
  exit "$status"
}
done_() { exit "$1"; }

mkdir -p "$W" "$SPLIT" || { echo "FINGERSPELLING-L1-V2-DONE 1"; exit 1; }
: > "$LOG"
trap finish EXIT
trap 'exit 143' TERM INT HUP

case "$RUN" in ''|*[!A-Za-z0-9._-]*) alert "FSL2_RUN must be set (letters, digits, . _ -)"; done_ 1 ;; esac
case $PHASE in train|validate) ;; *) alert "FSL2_PHASE must be train or validate"; done_ 1 ;; esac
[ -n "$DECL" ] || { alert "FSL2_DECLARED is not set: nothing runs without the declared v2 rule's SHA-256"; done_ 1; }
got=$(sha256sum reports/fingerspelling_instrument_rule_v2.md | cut -d' ' -f1)
[ "$got" = "$DECL" ] || { alert "the v2 rule's SHA-256 $got differs from FSL2_DECLARED"; done_ 1; }
grep -q "Status: DECLARED" reports/fingerspelling_instrument_rule_v2.md || { alert "the v2 rule is not declared"; done_ 1; }
digest=$(python $T code-digest) || { alert "code digest failed"; done_ 1; }
grep -q "Code digest: \`$digest\`" reports/fingerspelling_instrument_rule_v2.md || { alert "this checkout's code digest $digest is not the declared one"; done_ 1; }

gpu=$(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | head -1)
[ "$gpu" = "$EXPECT_GPU" ] || { alert "GPU is '$gpu', expected '$EXPECT_GPU'"; done_ 1; }
step timeout -k 60 "$STEP_TIMEOUT" uv pip install -q 'pyarrow==27.0.0' 'protobuf==7.37.1' || { alert "pyarrow/protobuf install failed"; done_ 1; }

# ---- split files (Route A; harmless for Route B): fetched from R2, each SHA-256 against its pin, before anything reads them ------------
run_in "$STEP_TIMEOUT" fetch-split --out-dir "$SPLIT" || { alert "split files missing or not the pinned ones"; done_ 1; }

if [ "$PHASE" = validate ]; then
  # every metadata/SHA-only check (incl. the complete G0 extraction manifest written by g0-prepare) BEFORE the once-only read
  run_in "$STEP_TIMEOUT" preflight --config "$C" --run "$RUN" --declared-sha "$DECL" --split-dir "$SPLIT" \
    || { alert "preflight failed (e.g. g0-prepare not complete): nothing read"; done_ 1; }
  run_in "$VALIDATE_TIMEOUT" validate --config "$C" --run "$RUN" --declared-sha "$DECL" --split-dir "$SPLIT" --device "$DEV" \
    --out-dir "$W/validate-$TS" || { alert "validate failed"; done_ 1; }
  done_ 0
fi

# ---- smoke: two cache files of the route's training source (aslfs2023 for Route A), CPU then GPU ---------------------------------------
run_in "$STEP_TIMEOUT" smoke --config "$C" --split-dir "$SPLIT" --device cpu --out-dir "$W/smoke" || { alert "smoke (cpu) failed"; done_ 2; }
run_in "$STEP_TIMEOUT" smoke --config "$C" --split-dir "$SPLIT" --device "$DEV" --out-dir "$W/smoke" || { alert "smoke ($DEV) failed"; done_ 2; }
if [ "${SMOKE:-0}" = 1 ]; then
  step echo "SMOKE done"
  done_ 0
fi

# ---- start marker, then train -----------------------------------------------------------------------------------------------------------
run_in "$STEP_TIMEOUT" start --config "$C" --run "$RUN" --declared-sha "$DECL" || { alert "the start marker refused"; done_ 1; }
run_in "$TRAIN_TIMEOUT" train --config "$C" --run "$RUN" --declared-sha "$DECL" --split-dir "$SPLIT" --device "$DEV" \
  --out-dir "$W/out-$RUN" || { alert "train failed (stored checkpoints are kept)"; done_ 1; }
step echo "run $RUN trained"
done_ 0
