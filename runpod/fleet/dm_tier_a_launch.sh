#!/bin/bash
# dm_tier_a_launch.sh: launcher (Mac) for Tier A of the DailyMoth news word bank (scripts/dm_tier_a.py) on ONE NVIDIA L40S.
# v3d (sign-recognizer-v3d) is the pipeline selector, loaded only by scripts/word_bank.py's load_selector, which refuses every instrument;
# no instrument is imported (tests/test_dm_tier_a.py). Reads S1's states and the Tier A plan under acquisition/2026-12-29-v1/dm-news-bank-v1/
# (GuardedFetch for the filtered prefix) and ASLLRP's pinned manifest, tables, pairs and gloss map (train and val signers; Ben never read).
# Writes once under .../dm-news-bank-v1/s2a/. Two phases, each its own pod run, so the validation is pinned before any bank-train read:
#   PHASE=validate  smoke (64 utterances, timed, nothing written), then the ASLLRP validation, a corrected re-measurement (dev half chooses
#                   the gate by word bank v1's declared rule under reports/dm_tier_a_gate_amendment.md, which must be declared and pinned
#                   in scripts/dm_tier_a.py AMENDMENT_SHA256; report half read once): validation.json
#   PHASE=run       smoke (the shard's first 64 items, timed; nothing written), then the bank-train spotting, then merge (tier-a.jsonl last)
# COMMIT must be a full 40-hex commit; the bundle is always rebuilt from it. WORKERS (default 8) are the state-loading threads, set
# explicitly (never from nproc: run_job_pod.sh exports OMP_NUM_THREADS=8 and GNU nproc honours it). The job exits non-zero after the last
# failed attempt or a failed smoke, so the pod never records JOB-DONE 0 on a failure.
#
# Usage (Mac):  COMMIT=<40-hex> PHASE=validate bash runpod/fleet/dm_tier_a_launch.sh
#               COMMIT=<40-hex> PHASE=run PLAN_SHA=<tier-a plan sha256> VALIDATION_SHA=<validation.json sha256> bash runpod/fleet/dm_tier_a_launch.sh
# The plan comes first, on the Mac: python scripts/dm_tier_a.py plan --store r2 --lemmas-sha256 <L> --s1-plan-sha256 <P> --upload
set -euo pipefail
: "${COMMIT:?set COMMIT}"; : "${PHASE:?set PHASE to validate or run}"
[[ "$COMMIT" =~ ^[0-9a-f]{40}$ ]] || { echo "ALERT COMMIT must be a full 40-hex commit SHA"; exit 2; }
OPS=~/.sign-translator-ops
cd "$OPS"
B=code-dmtiera-$COMMIT.tgz
rm -f "$B"
bash make_bundle_at.sh "$COMMIT" "$B"
W=${WORKERS:-8}
ENV="export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4 MALLOC_ARENA_MAX=2"
T="python scripts/dm_tier_a.py"
CACHE=/root/dm-tier-a-cache
retry() { echo "{ ok=0; for a in 1 2 3; do $1 && { ok=1; break; }; echo RETRY-\$a; sleep 30; done; [ \$ok = 1 ]; }"; }
case "$PHASE" in
  validate)
    V="$T validate --store r2 --device cuda --cache-dir $CACHE --workers $W"
    CMD="$ENV && nvidia-smi -L && $V --smoke 64 && $(retry "$V")";;
  run)
    : "${PLAN_SHA:?set PLAN_SHA}"; : "${VALIDATION_SHA:?set VALIDATION_SHA}"
    [[ "$PLAN_SHA" =~ ^[0-9a-f]{64}$ && "$VALIDATION_SHA" =~ ^[0-9a-f]{64}$ ]] || { echo "ALERT PLAN_SHA and VALIDATION_SHA must be 64-hex"; exit 2; }
    R="$T run --store r2 --device cuda --cache-dir $CACHE --workers $W --plan-sha256 $PLAN_SHA --validation-sha256 $VALIDATION_SHA --shard 0 --shards 1"
    CMD="$ENV && nvidia-smi -L && $R --smoke 64 && $(retry "$R") && $T merge --store r2 --shards 1";;
  *) echo "ALERT PHASE must be validate or run"; exit 2;;
esac
source slot_wait.sh
wait_slot gpu
GPU_STRICT=1 DISK=60 BUNDLE="$B" bash run_job_pod.sh dm-tier-a-$PHASE "$CMD" >> job_dm-tier-a-$PHASE.log 2>&1
grep -q "JOB-DONE 0" job_dm-tier-a-$PHASE.log && echo "DM-TIER-A-$PHASE-DONE $(date -u +%H:%M) UTC" || { echo "ALERT DM Tier A $PHASE did not end cleanly"; exit 1; }
