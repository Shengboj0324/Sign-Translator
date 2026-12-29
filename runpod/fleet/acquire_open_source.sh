#!/bin/bash
# acquire_open_source.sh: launcher for one source of scripts/acquire_open_sources.py, run from the Mac. PREPARED, NOT LAUNCHED.
# One small CPU pod (8 vCPU, no GPU; ~$0.32-0.37/h at the 12-29 CPU3/CPU5 general-purpose rates) streams the source's frozen listing
# (data/acquisition_listings/<slug>.jsonl) straight into private R2 under the source's prefix (no local copy; write-once; a record per
# file; publisher checksums checked; LICENCE.txt, SOURCE.json, then MANIFEST.json last), then re-checks sizes and a 40-file SHA-256
# sample. Resumable: a relaunch skips every recorded file.
#
# Before launching (not automated here):
#   1. The owner's go for THIS source (reports/research/data_needs_and_sources.md section 4).
#   2. For dm70-full / popsign-v2.1-new only: the owner's written approval of the flagged route, then OWNER_FLAG=1.
#   3. Total Runpod spend stays <= $6/h with every running pod counted (check the pod list first).
#   4. aslsignbank-videos and popsign-v2.1-new have no frozen listing yet: run `list <slug>` first (polite, sequential; on the Mac is fine).
#
# Usage (Mac):  COMMIT=<frozen commit> SLUG=<slug> [PAR=4] [OWNER_FLAG=1] bash runpod/fleet/acquire_open_source.sh
set -euo pipefail
: "${COMMIT:?set COMMIT to the frozen commit to bundle}"
: "${SLUG:?set SLUG to one of: dm70-full gigahands-hand-poses mysign studio-galt aslsignbank-videos popsign-v2.1-new}"
FLAG=""
if [ "${OWNER_FLAG:-0}" = "1" ]; then FLAG="--owner-approved-direct-links"; fi
OPS=~/.sign-translator-ops
cd "$OPS"
B=code-open-${COMMIT:0:8}.tgz
bash make_bundle_at.sh "$COMMIT" "$B"
source slot_wait.sh
wait_slot cpu
CPU=8 DISK=40 BUNDLE="$B" BAD_DCS="US-NC-1 US-MO-1" bash run_job_pod.sh "acq-$SLUG" \
  "python scripts/acquire_open_sources.py run $SLUG --store r2 --parallel ${PAR:-4} $FLAG && python scripts/acquire_open_sources.py verify $SLUG --store r2 --sample 40" >> "job_acq-$SLUG.log" 2>&1
grep -q "JOB-DONE 0" "job_acq-$SLUG.log" && echo "ACQ-$SLUG-DONE $(date -u +%H:%M) UTC" || echo "ALERT $SLUG acquisition did not end cleanly"
