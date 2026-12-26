#!/bin/bash
# fingerspelling_l1.sh — instrument L1: the CTC fingerspelling recogniser on FSboard landmarks (scripts/fingerspelling_l1.py; config
# configs/fingerspelling/l1_v1.json; rule reports/fingerspelling_instrument_rule.md, a DRAFT until declared). Trains on FSboard train signers only;
# dev is a hashed subset of train signers; training loads train cache files only (test signers are checked disjoint from the test files'
# JSON index alone); FSboard test landmarks are read only by the validate phase, after the rule is declared. Training ends at a low learning
# rate whether it stops on epochs or on its time budget (the schedule runs on max(step share, time share)).
#
#   FSL1_PHASE=train FSL1_RUN=<name> SMOKE=1 bash runpod/fleet/fingerspelling_l1.sh      cache (write-once, skips stored shards), then the smoke only
#   FSL1_PHASE=train FSL1_RUN=<name> bash runpod/fleet/fingerspelling_l1.sh              cache, smoke, start marker, train (<= budget_hours), upload
#   FSL1_PHASE=validate FSL1_RUN=<name> FSL1_DECLARED=<sha256> bash ...                  the declared validation on FSboard test signers
#
# Pod: one L40S (GPU_STRICT=1 GPU="NVIDIA L40S"), launched by run_job_pod.sh: repo at $ST_REPO, r2env sourced, venv on PATH.
# Cost (estimate, $1.09/L40S-h): cache 0.3-0.5 h (first run only; ~70-140 GB of source shards streamed, ~5-10 GB of cache written), smoke
# 5 min, training capped by the config's budget_hours (5 h) plus at most one eval: <= 6 h in all, <= $6.6. Validate: ~0.5 h, ~$0.6.
# Timeouts: install, smoke 30 min; cache CACHE_TIMEOUT 3 h; train TRAIN_TIMEOUT 6.5 h; validate 2 h; uploads 20 min; each plus a 60 s grace.
# Write-once: every R2 object (cache files, manifest, checkpoints, metrics, start marker, log) is created by a conditional put and never replaced.
# The run folder must be empty and the start marker absent, or the job stops before training.
# stdout and the uploaded log carry counts, steps, elapsed time and status only: losses and error rates are in files under
# training-runs/fingerspelling-l1-v1/runs/<run>/.
# Ends with FINGERSPELLING-L1-DONE <status> (0 done, 1 failed, 2 the smoke stopped the job).
[ -f "${R2ENV:-/root/r2env.sh}" ] && source "${R2ENV:-/root/r2env.sh}"
export PATH=${VENV_BIN:-/root/venv/bin}:$PATH
THREADS=${THREADS:-8}
export OMP_NUM_THREADS=$THREADS MKL_NUM_THREADS=$THREADS OPENBLAS_NUM_THREADS=$THREADS
cd "${ST_REPO:-/root/work/Sign-Translator}" || { echo "FINGERSPELLING-L1-DONE 1"; exit 1; }
set -uo pipefail
P=training-runs/fingerspelling-l1-v1
T=scripts/fingerspelling_l1.py
C=${FSL1_CONFIG:-configs/fingerspelling/l1_v1.json}
PHASE=${FSL1_PHASE:-none}
RUN=${FSL1_RUN:-}
TS=$(date -u +%Y%m%dT%H%M%SZ)
W=${WORK:-/root/fingerspelling-l1}
DEV=${DEVICE:-cuda}
EXPECT_GPU=${EXPECT_GPU:-NVIDIA L40S}
STEP_TIMEOUT=${STEP_TIMEOUT:-1800}
CACHE_TIMEOUT=${CACHE_TIMEOUT:-10800}
TRAIN_TIMEOUT=${TRAIN_TIMEOUT:-23400}
VALIDATE_TIMEOUT=${VALIDATE_TIMEOUT:-7200}
UPLOAD_TIMEOUT=${UPLOAD_TIMEOUT:-1200}
CACHE_WORKERS=${CACHE_WORKERS:-6}
MIN_FREE_GB=${MIN_FREE_GB:-20}
LOG=$W/fingerspelling_l1.log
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
  timeout -k 60 "$UPLOAD_TIMEOUT" python $T upload-log --file "$LOG" --key "$LOGKEY" || echo "ALERT log upload failed"
  echo "FINGERSPELLING-L1-DONE $status"
  exit "$status"
}
done_() { exit "$1"; }

mkdir -p "$W" || { echo "FINGERSPELLING-L1-DONE 1"; exit 1; }
: > "$LOG"
trap finish EXIT
trap 'exit 143' TERM INT HUP

case "$RUN" in ''|*[!A-Za-z0-9._-]*) alert "FSL1_RUN must be set (letters, digits, . _ -)"; done_ 1 ;; esac
case $PHASE in train|validate) ;; *) alert "FSL1_PHASE must be train or validate"; done_ 1 ;; esac

gpu=$(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | head -1)
[ "$gpu" = "$EXPECT_GPU" ] || { alert "GPU is '$gpu', expected '$EXPECT_GPU'"; done_ 1; }
free_gb=$(df -Pk "$W" | awk 'NR==2 {print int($4 / 1048576)}')
[ "${free_gb:-0}" -ge "$MIN_FREE_GB" ] || { alert "$free_gb GB free on $W, under $MIN_FREE_GB"; done_ 1; }
step timeout -k 60 "$STEP_TIMEOUT" uv pip install -q 'pyarrow==27.0.0' 'protobuf==7.37.1' || { alert "pyarrow/protobuf install failed"; done_ 1; }
step python -c "import google.protobuf, pyarrow; print('protobuf', google.protobuf.__version__, 'pyarrow', pyarrow.__version__)" \
  || { alert "protobuf/pyarrow import failed"; done_ 1; }

if [ "$PHASE" = validate ]; then
  [ -n "${FSL1_DECLARED:-}" ] || { alert "FSL1_DECLARED is not set: no test signer is read without the declared rule's SHA-256"; done_ 1; }
  run_in "$VALIDATE_TIMEOUT" validate --config "$C" --run "$RUN" --declared-sha "$FSL1_DECLARED" --device "$DEV" --out-dir "$W/validate-$TS" \
    || { alert "validate failed"; done_ 1; }
  done_ 0
fi

# ---- completeness: every (study, split) source set complete before anything is cached (FSL1_ALLOW_PARTIAL=1 skips it) ------------------
allow=(); [ "${FSL1_ALLOW_PARTIAL:-0}" = 1 ] && allow=(--allow-partial)
if [ "${FSL1_ALLOW_PARTIAL:-0}" != 1 ]; then
  run_in "$STEP_TIMEOUT" sources --require-complete || { alert "the FSboard source set is incomplete: nothing cached or trained"; done_ 1; }
fi

# ---- cache: every source shard listed now -> cache-v1 (write-once; stored shards skipped). Counts only in the log. ----------------------
run_in "$CACHE_TIMEOUT" cache --workers "$CACHE_WORKERS" ${allow[@]+"${allow[@]}"} || { alert "cache failed (stored cache files are kept)"; done_ 1; }

# ---- smoke: a tiny model on two train cache shards, CPU then GPU: the loss falls, decoding and every control run ----------------------
SMOKE_KEYS=$(python -c "
import os, sys
sys.path.insert(0, '.')
from signtranslator.data.text_motion_dataset import R2Store
from signtranslator.data_engineering import fsboard as F
keys = [k for k in R2Store(os.environ).list(f'{F.FSBOARD_PREFIX}/{F.CACHE_VERSION}/daun_v3/train/') if k.endswith('.npz')][:2]
print(' '.join(keys))") || { alert "no train cache keys"; done_ 2; }
[ -n "$SMOKE_KEYS" ] || { alert "no train cache keys"; done_ 2; }
run_in "$STEP_TIMEOUT" smoke --config "$C" --cache-keys $SMOKE_KEYS --device cpu || { alert "smoke (cpu) failed"; done_ 2; }
run_in "$STEP_TIMEOUT" smoke --config "$C" --cache-keys $SMOKE_KEYS --device "$DEV" || { alert "smoke ($DEV) failed"; done_ 2; }
if [ "${SMOKE:-0}" = 1 ]; then
  step echo "SMOKE done"
  done_ 0
fi

# ---- train ------------------------------------------------------------------------------------------------------------------------------
run_in "$STEP_TIMEOUT" start --config "$C" --run "$RUN" || { alert "the start marker refused"; done_ 1; }
run_in "$TRAIN_TIMEOUT" train --config "$C" --run "$RUN" --device "$DEV" --out-dir "$W/out-$RUN" ${allow[@]+"${allow[@]}"} \
  || { alert "train failed (stored checkpoints are kept)"; done_ 1; }
step echo "run $RUN trained"
done_ 0
