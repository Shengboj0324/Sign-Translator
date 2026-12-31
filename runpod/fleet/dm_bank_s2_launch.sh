#!/bin/bash
# dm_bank_s2_launch.sh: launcher (Mac) for S2b of the DailyMoth news word bank (scripts/dm_bank_spot.py) on one 32-vCPU CPU pod:
# features (every S1 item, 24 fps, per-episode z-scores, physical flags), then Tier B spotting on bank-dev with 400 size-matched null pseudo-lemmas per positive-count band
# (the threshold fit's input; bank-dev only, see below). Reads S1's outputs and the filtered prefix's captions only (GuardedFetch); writes once
# under acquisition/2026-12-29-v1/dm-news-bank-v1/s2/. No instrument is imported. Resumable: finished episodes and shards are skipped.
# Smoke first: the features of the first episode, then the bank-dev spot of 8 lemmas, must finish before the full run.
# Needs S1's DONE.json and the lemma plan (dm_bank_spot.py lemmas --upload, run on the Mac; its SHA-256 is LEMMAS_SHA).
#
# Per reports/dm_bank_tierb_rule.md this job spots bank-dev only. Bank-train is spotted only after `dm_bank_build.py decide-tierb` stored a
# decision that keeps Tier B (`dm_bank_spot.py spot --split bank-train --tierb-decision-sha256 <sha>` refuses otherwise).
#
# PHASE=bank-train (after the verdict kept Tier B): the bank-train spot only. TIERB_SHA (the stored s3/tierb-decision.json's sha256) is
# required and must keep Tier B (the spot refuses otherwise, smoke included); features are already stored and are not touched. Smoke
# first (8 lemmas, nothing written, peak worker RSS x WORKERS <= 85% of memory.max), then the spot; it stops after the bank-train spot.
#
# Usage (Mac):  COMMIT=<40-hex commit> PLAN_SHA=<S1 plan sha256> LEMMAS_SHA=<lemmas sha256> bash runpod/fleet/dm_bank_s2_launch.sh
#               PHASE=bank-train COMMIT=<40-hex> PLAN_SHA=<S1 plan sha256> LEMMAS_SHA=<lemmas sha256> TIERB_SHA=<decision sha256> bash runpod/fleet/dm_bank_s2_launch.sh
# Then (Mac): dm_bank_spot.py assign; dm_bank_build.py fit-thresholds, gate, leak-check (secret by path), build.
set -euo pipefail
: "${COMMIT:?set COMMIT}"; : "${PLAN_SHA:?set PLAN_SHA}"; : "${LEMMAS_SHA:?set LEMMAS_SHA}"
[[ "$COMMIT" =~ ^[0-9a-f]{40}$ ]] || { echo "ALERT COMMIT must be a full 40-hex commit SHA"; exit 2; }
[[ "$PLAN_SHA" =~ ^[0-9a-f]{64}$ && "$LEMMAS_SHA" =~ ^[0-9a-f]{64}$ ]] || { echo "ALERT PLAN_SHA and LEMMAS_SHA must be 64-hex"; exit 2; }
PHASE=${PHASE:-bank-dev}
case "$PHASE" in
  bank-dev) ;;
  bank-train) : "${TIERB_SHA:?set TIERB_SHA}"; [[ "$TIERB_SHA" =~ ^[0-9a-f]{64}$ ]] || { echo "ALERT TIERB_SHA must be 64-hex"; exit 2; };;
  *) echo "ALERT PHASE must be bank-dev or bank-train"; exit 2;;
esac
OPS=~/.sign-translator-ops
cd "$OPS"
B=code-dmbank-$COMMIT.tgz
rm -f "$B"
bash make_bundle_at.sh "$COMMIT" "$B"
# Workers set explicitly (WORKERS, default 16), never from nproc (run_job_pod.sh exports OMP_NUM_THREADS=8 and GNU nproc honours it: S1's
# first run got 4 workers). 16: S2 loads no MediaPipe (S1's MediaPipe workers peaked at 4.1-4.8 GB; S2's features and fork-shared
# spotting workers are far smaller), and the features smoke (one episode) fails if its peak RSS x 16 exceeds 85% of memory.max.
# MALLOC_ARENA_MAX=2, one BLAS/OpenMP thread per worker. Features go through one shared queue of item chunks; spotting through one queue
# of lemmas.
W=${WORKERS:-16}
S="python scripts/dm_bank_spot.py"
F="$S features --store r2 --plan-sha256 $PLAN_SHA --workers $W"
D="$S spot --store r2 --lemmas-sha256 $LEMMAS_SHA --split bank-dev --null 400 --workers $W"
ENV="export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 MALLOC_ARENA_MAX=2"
if [ "$PHASE" = bank-train ]; then
  T="$S spot --store r2 --lemmas-sha256 $LEMMAS_SHA --split bank-train --tierb-decision-sha256 $TIERB_SHA --workers $W"
  NAME=dm-bank-s2-bank-train
  CMD="$ENV; $T --smoke-lemmas 8 --check-memory-for $W && $T"
else
  NAME=dm-bank-s2
  CMD="$ENV; $F --shard 0 --shards 217 --workers 1 --check-memory-for $W && $F && $D --smoke-lemmas 8 && $D"
fi
source slot_wait.sh
wait_slot cpu
CPU=32 DISK=60 BUNDLE="$B" BAD_DCS="US-NC-1 US-MO-1" bash run_job_pod.sh $NAME "$CMD" >> job_$NAME.log 2>&1
grep -q "JOB-DONE 0" job_$NAME.log && echo "DM-BANK-S2-$PHASE-DONE $(date -u +%H:%M) UTC" || { echo "ALERT DM bank S2 $PHASE did not end cleanly"; exit 1; }
