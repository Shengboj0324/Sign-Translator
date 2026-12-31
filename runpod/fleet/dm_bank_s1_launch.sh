#!/bin/bash
# dm_bank_s1_launch.sh: launcher (Mac) for S1 of the DailyMoth news word bank (scripts/dm_bank_extract.py) on one 32-vCPU CPU pod per shard.
# Reads only the training-safe filtered prefix through GuardedFetch (refused unless MANIFEST.json records the caption check); writes once
# under acquisition/2026-12-29-v1/dm-news-bank-v1/s1/. No instrument is imported (tests/test_dm_bank.py). Resumable: rerun the same command.
# Smoke first: the shard's first 7 episodes, 16 items each (real write-once outputs, no shard marker) must pass dm_bank_extract.smoke_verdict
# (>= 90% converted, mean hand tracking and forearm >= 0.85, >= 8 frames/s per worker, >= 4 frames/s per requested worker over the whole
# pool) before the full shard runs.
# The job exits non-zero when the smoke fails or the last of three attempts fails, so the pod never records JOB-DONE 0 on a failure
# (review N2). COMMIT must be a full 40-hex commit; the bundle is always rebuilt from it (review N3: no stale short-named bundle).
# The plan must exist (dm_bank_extract.py plan --upload); its SHA-256 is PLAN_SHA.
#
# Usage (Mac):  COMMIT=<40-hex commit> PLAN_SHA=<plan sha256> SHARD=0 SHARDS=2 bash runpod/fleet/dm_bank_s1_launch.sh
# After every shard: python scripts/dm_bank_extract.py merge --store r2 --plan-sha256 $PLAN_SHA --shards $SHARDS (Mac; DONE.json last)
set -euo pipefail
: "${COMMIT:?set COMMIT}"; : "${PLAN_SHA:?set PLAN_SHA}"; : "${SHARD:?set SHARD}"; : "${SHARDS:?set SHARDS}"
[[ "$COMMIT" =~ ^[0-9a-f]{40}$ ]] || { echo "ALERT COMMIT must be a full 40-hex commit SHA"; exit 2; }
[[ "$PLAN_SHA" =~ ^[0-9a-f]{64}$ ]] || { echo "ALERT PLAN_SHA must be a 64-hex SHA-256"; exit 2; }
OPS=~/.sign-translator-ops
cd "$OPS"
B=code-dmbank-$COMMIT.tgz
rm -f "$B"
bash make_bundle_at.sh "$COMMIT" "$B"
PRE="DEBIAN_FRONTEND=noninteractive apt-get update -qq >/dev/null 2>&1; DEBIAN_FRONTEND=noninteractive apt-get install -y -qq libegl1 libgles2 libgl1 ffmpeg >/dev/null 2>&1; which ffmpeg >/dev/null && uv pip install --reinstall -q opencv-contrib-python-headless && python -c 'import cv2'"
# Workers: set explicitly (WORKERS, default 28 on the 32-vCPU pod), never from nproc: the first S1 run (05ae954) took nproc - 4 and ran
# about 4 busy workers, one episode each (~51 frames/s for the pod). Items now go through one shared queue in chunks of 4, the raw video
# is downloaded once per pod into a shared cache, the job logs what it sees of the CPUs, and the smoke (7 episodes x 16 items: enough
# tasks for every worker) also checks the whole pool's throughput.
W=${WORKERS:-28}
X="python scripts/dm_bank_extract.py run --store r2 --plan-sha256 $PLAN_SHA --shard $SHARD --shards $SHARDS --models-dir /root/work/models --workers $W --min-workers 24 --video-cache /root/dm-bank-videos"
RUN="{ ok=0; for a in 1 2 3; do OMP_NUM_THREADS=1 $X && { ok=1; break; }; echo RETRY-\$a; sleep 30; done; [ \$ok = 1 ]; }"
source slot_wait.sh
wait_slot cpu
CPU=32 DISK=60 BUNDLE="$B" BAD_DCS="US-NC-1 US-MO-1" bash run_job_pod.sh dm-bank-s1-$SHARD \
  "$PRE && nproc && OMP_NUM_THREADS=1 $X --smoke-episodes 7 --smoke-items 16 && $RUN" >> job_dm-bank-s1-$SHARD.log 2>&1
grep -q "JOB-DONE 0" job_dm-bank-s1-$SHARD.log && echo "DM-BANK-S1-$SHARD-DONE $(date -u +%H:%M) UTC" || { echo "ALERT DM bank S1 shard $SHARD did not end cleanly"; exit 1; }
