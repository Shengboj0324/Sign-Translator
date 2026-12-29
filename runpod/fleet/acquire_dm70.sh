#!/bin/bash
# acquire_dm70.sh: launcher for the DailyMoth-70h val/test acquisition (scripts/acquire_dm70.py), run from the Mac.
# One small CPU pod (8 vCPU) streams Meta's public archives straight into private R2 under
# acquisition/2026-10-17-v1/dailymoth-70h-v1/ (write-once; MANIFEST.json last). No GPU. Expected < 1 h, < $1.
#
# Before launching (not automated here):
#   1. Owner's direct go for the download (the plan records it as an owner action).
#   2. Total Runpod spend stays <= $6/h with every running pod counted (check the pod list first).
#   3. Decision on dl.fbaipublicfiles.com/robots.txt ("User-agent: * / Disallow: /"): the publisher's README and
#      scripts/download_dm70.sh direct users to these exact URLs; this job fetches 2 named files once, no crawling.
#
# Usage (Mac):  COMMIT=<frozen commit of branch fresh-eval-set-plan> bash runpod/fleet/acquire_dm70.sh
set -euo pipefail
: "${COMMIT:?set COMMIT to the frozen commit to bundle}"
OPS=~/.sign-translator-ops
cd "$OPS"
B=code-dm70-${COMMIT:0:8}.tgz
bash make_bundle_at.sh "$COMMIT" "$B"
source slot_wait.sh
wait_slot cpu
CPU=8 DISK=40 BUNDLE="$B" BAD_DCS="US-NC-1 US-MO-1" bash run_job_pod.sh acq-dm70 \
  "python scripts/acquire_dm70.py run --store r2 && python scripts/acquire_dm70.py verify --store r2" >> job_acq-dm70.log 2>&1
grep -q "JOB-DONE 0" job_acq-dm70.log && echo "ACQ-DM70-DONE $(date -u +%H:%M) UTC" || echo "ALERT DM70 acquisition did not end cleanly"
