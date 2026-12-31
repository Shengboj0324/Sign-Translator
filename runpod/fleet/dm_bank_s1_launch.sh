#!/bin/bash
# dm_bank_s1_launch.sh: launcher (Mac) for S1 of the DailyMoth news word bank (scripts/dm_bank_extract.py) on one 32-vCPU CPU pod per shard.
# Reads only the training-safe filtered prefix through GuardedFetch (refused unless MANIFEST.json records the caption check); writes once
# under acquisition/2026-12-29-v1/dm-news-bank-v1/s1/. No instrument is imported (tests/test_dm_bank.py). Resumable: rerun the same command.
# Smoke first: the shard's first episode (real write-once outputs, no shard marker) must convert before the full shard runs.
# The plan must exist (dm_bank_extract.py plan --upload); its SHA-256 is PLAN_SHA.
#
# Usage (Mac):  COMMIT=<frozen commit> PLAN_SHA=<plan sha256> SHARD=0 SHARDS=2 bash runpod/fleet/dm_bank_s1_launch.sh
# After every shard: python scripts/dm_bank_extract.py merge --store r2 --plan-sha256 $PLAN_SHA --shards $SHARDS (Mac; DONE.json last)
set -euo pipefail
: "${COMMIT:?set COMMIT}"; : "${PLAN_SHA:?set PLAN_SHA}"; : "${SHARD:?set SHARD}"; : "${SHARDS:?set SHARDS}"
OPS=~/.sign-translator-ops
cd "$OPS"
B=code-dmbank-${COMMIT:0:8}.tgz
[ -f "$B" ] || bash make_bundle_at.sh "$COMMIT" "$B"
PRE="DEBIAN_FRONTEND=noninteractive apt-get update -qq >/dev/null 2>&1; DEBIAN_FRONTEND=noninteractive apt-get install -y -qq libegl1 libgles2 libgl1 ffmpeg >/dev/null 2>&1; which ffmpeg >/dev/null && uv pip install --reinstall -q opencv-contrib-python-headless && python -c 'import cv2'"
W='$(n=$(nproc); w=$((n-4)); [ $w -gt 28 ] && w=28; echo $w)'
X="python scripts/dm_bank_extract.py run --store r2 --plan-sha256 $PLAN_SHA --shard $SHARD --shards $SHARDS --models-dir /root/work/models --workers $W"
source slot_wait.sh
wait_slot cpu
CPU=32 DISK=60 BUNDLE="$B" BAD_DCS="US-NC-1 US-MO-1" bash run_job_pod.sh dm-bank-s1-$SHARD \
  "$PRE && OMP_NUM_THREADS=1 $X --smoke-episodes 1 && for a in 1 2 3; do OMP_NUM_THREADS=1 $X && break; echo RETRY-\$a; sleep 30; done" >> job_dm-bank-s1-$SHARD.log 2>&1
grep -q "JOB-DONE 0" job_dm-bank-s1-$SHARD.log && echo "DM-BANK-S1-$SHARD-DONE $(date -u +%H:%M) UTC" || echo "ALERT DM bank S1 shard $SHARD did not end cleanly"
