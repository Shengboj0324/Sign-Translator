#!/bin/bash
# dm70_extract_launch.sh: launcher (Mac) for the fresh sets' hand-presence extraction (scripts/dm70_extract.py) on one CPU pod.
# The pinned monocular extractor and the hand-presence value only: no instrument is imported (tests/test_dm70_extract.py).
# Writes once under acquisition/2026-10-17-v1/youtube-asl-v1/round20/dm70-fresh-v1/extraction/ (DONE.json last).
# The plan (dm70_fresh_set.py plan --upload) must exist; its SHA-256 is PLAN_SHA. Never POD=: a fresh pod from the pool or a new one.
#
# The job exits non-zero after the last failed attempt (2026-12-31, dm-news-bank review N2: the loop used to end with sleep's 0).
#
# Usage (Mac):  COMMIT=<frozen commit> PLAN_SHA=<plan sha256> bash runpod/fleet/dm70_extract_launch.sh
set -euo pipefail
: "${COMMIT:?set COMMIT to the frozen commit to bundle}"; : "${PLAN_SHA:?set PLAN_SHA to the SHA-256 of the plan}"
OPS=~/.sign-translator-ops
cd "$OPS"
B=code-dm70x-${COMMIT:0:8}.tgz
bash make_bundle_at.sh "$COMMIT" "$B"
PRE="DEBIAN_FRONTEND=noninteractive apt-get update -qq >/dev/null 2>&1; DEBIAN_FRONTEND=noninteractive apt-get install -y -qq libegl1 libgles2 libgl1 ffmpeg >/dev/null 2>&1; which ffmpeg >/dev/null && uv pip install --reinstall -q opencv-contrib-python-headless && python -c 'import cv2'"
W='$(n=$(nproc); w=$((n-2)); [ $w -gt 12 ] && w=12; echo $w)'
X="python scripts/dm70_extract.py run --store r2 --plan-sha256 $PLAN_SHA --models-dir /root/work/models --workers $W"
source slot_wait.sh
wait_slot cpu
CPU=16 DISK=40 BUNDLE="$B" BAD_DCS="US-NC-1 US-MO-1" bash run_job_pod.sh dm70-extract \
  "$PRE && { ok=0; for a in 1 2 3; do OMP_NUM_THREADS=1 $X && { ok=1; break; }; echo RETRY-\$a; sleep 30; done; [ \$ok = 1 ]; }" >> job_dm70-extract.log 2>&1
grep -q "JOB-DONE 0" job_dm70-extract.log && echo "DM70-EXTRACT-DONE $(date -u +%H:%M) UTC" || echo "ALERT DM70 extraction did not end cleanly"
