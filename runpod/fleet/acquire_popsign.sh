#!/bin/bash
# acquire_popsign.sh: launcher for the PopSign ASL v1.0 mirror (scripts/acquire_popsign.py), run from the Mac.
# One small CPU pod (8 vCPU, no GPU) streams the 1,317 official per-sign tars (1,239,153,041,408 bytes) from
# signdata.cc.gatech.edu straight into private R2 under acquisition/2026-10-17-v1/popsign-v1/ (no local copy; write-once;
# a record per tar; LICENCE.txt, SOURCE.json, then MANIFEST.json last), then re-checks the size of every tar and the
# SHA-256 of a 40-tar sample. A smoke of 3 files (2 single-PUT, 1 multipart) runs before the bulk.
# Resumable: a relaunch skips every recorded tar. Expected 7-24 h (source measured from the Mac at 7 MB/s per stream,
# 17 MB/s with 4 streams); pod ~$0.2/h, so ~$2-5. R2 storage ~1.24 TB (~$18.6 a month).
#
# Before launching (not automated here):
#   1. Owner's go for the download (given 2026-12-29 UTC).
#   2. Total Runpod spend stays <= $6/h with every running pod counted (check the pod list first).
#
# Usage (Mac):  COMMIT=<frozen commit of branch popsign-v1-mirror> [PAR=6] bash runpod/fleet/acquire_popsign.sh
set -euo pipefail
: "${COMMIT:?set COMMIT to the frozen commit to bundle}"
OPS=~/.sign-translator-ops
cd "$OPS"
B=code-popsign-${COMMIT:0:8}.tgz
bash make_bundle_at.sh "$COMMIT" "$B"
source slot_wait.sh
wait_slot cpu
CPU=8 DISK=40 BUNDLE="$B" BAD_DCS="US-NC-1 US-MO-1" bash run_job_pod.sh acq-popsign \
  "python scripts/acquire_popsign.py run --store r2 --parallel ${PAR:-6} && python scripts/acquire_popsign.py verify --store r2 --sample 40" >> job_acq-popsign.log 2>&1
grep -q "JOB-DONE 0" job_acq-popsign.log && echo "ACQ-POPSIGN-DONE $(date -u +%H:%M) UTC" || echo "ALERT PopSign acquisition did not end cleanly"
