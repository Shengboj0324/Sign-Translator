#!/bin/bash
# dm_bank_s1_launch.sh: launcher (Mac) for S1 of the DailyMoth news word bank (scripts/dm_bank_extract.py) on one 32-vCPU CPU pod per shard.
# Reads only the training-safe filtered prefix through GuardedFetch (refused unless MANIFEST.json records the caption check); writes once
# under acquisition/2026-12-29-v1/dm-news-bank-v1/s1/. No instrument is imported (tests/test_dm_bank.py). Resumable: rerun the same command.
# Smoke first: the shard's first 48 not-yet-reported items (real write-once outputs, no shard marker) must pass
# dm_bank_extract.smoke_verdict and memory_verdict (>= 90% of the items extracted in this run converted, mean hand tracking and forearm
# >= 0.85, >= 8 frames/s per worker, >= 4 frames/s per requested worker over the whole pool, peak RSS x workers <= 85% of memory.max)
# before the full shard runs.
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
# Workers: set explicitly (WORKERS, default 12), never from nproc. The first S1 run (05ae954) took nproc - 4 = 4: run_job_pod.sh exports
# OMP_NUM_THREADS=8 and GNU nproc honours it. 12, not 28: a MediaPipe worker peaks at 4.1-4.8 GB RSS (measured on the running pods) and the
# cgroup limit is 64 GB; the smoke fails if peak RSS x workers exceeds 85% of memory.max. MALLOC_ARENA_MAX=2 and one BLAS/OpenMP thread
# per worker (torch and OpenCV are set to one thread in each worker; MediaPipe's own threads cannot be set). Items go through one shared
# queue in chunks of 4; each raw video is downloaded once per pod into a shared cache. The smoke takes the shard's first 48 items that have
# no report yet (an earlier run may have done the first episodes), counts only items extracted in this run, and checks conversion,
# tracking, per-worker and whole-pool throughput and memory.
W=${WORKERS:-12}; MINW=${MIN_WORKERS:-12}
ENV="export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 NUMEXPR_NUM_THREADS=1 MALLOC_ARENA_MAX=2"
X="python scripts/dm_bank_extract.py run --store r2 --plan-sha256 $PLAN_SHA --shard $SHARD --shards $SHARDS --models-dir /root/work/models --workers $W --min-workers $MINW --video-cache /root/dm-bank-videos"
RUN="{ ok=0; for a in 1 2 3; do $X && { ok=1; break; }; echo RETRY-\$a; sleep 30; done; [ \$ok = 1 ]; }"
source slot_wait.sh
wait_slot cpu
CPU=32 DISK=60 BUNDLE="$B" BAD_DCS="US-NC-1 US-MO-1" bash run_job_pod.sh dm-bank-s1-$SHARD \
  "$PRE && $ENV && nproc && $X --smoke 48 && $RUN" >> job_dm-bank-s1-$SHARD.log 2>&1
grep -q "JOB-DONE 0" job_dm-bank-s1-$SHARD.log && echo "DM-BANK-S1-$SHARD-DONE $(date -u +%H:%M) UTC" || { echo "ALERT DM bank S1 shard $SHARD did not end cleanly"; exit 1; }
