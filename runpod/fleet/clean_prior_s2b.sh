#!/usr/bin/env bash
# clean_prior_s2b.sh — clean retrain stage 2b: one leg of the fresh clean prior P0 (seed 1) on T-c′ (stage 2's clean_prior_s2.sh
# with --seed 1 and stage 2b's run names; reports/clean_retrain_stage2b_rule.md). PREPARED, NOT LAUNCHED: stage 2b runs
# only under its own declared rule. From stage 2's header (docs/research/clean_retrain_stage2_plan.md 3.2 and 5.1 item 4): round5_prior.sh is not
# reused: it pins round3c's TMSHA and WLASL weights, and its cosine length is always --steps.
#
#   LEG=l11c  : from scratch, lr 3e-4, warm-up 1000, ASLLVD and RIT at weight 60, a 60000-step cosine STOPPED at 20000
#               (--steps 20000 --schedule-steps 60000), as L11c ran (run.json: --steps 60000, used at step 20000).
#   LEG=f12   : from the l11c leg's step 20000 (INIT_SHA required), ASLLVD and RIT at weight 3, a fresh cosine of
#               F12_STEPS steps: 21000 (epoch-matched, the default; PT2 kept it) or 60000 (recipe-matched).
# Both: W14b's chain's architecture and arguments (d_model 384, feed-forward 1536, 6 temporal layers, depth 2, 4 text
# layers, byte text encoder, locus conditioning, history dropout 0.5, history stages 1, part-valid loss, batch 64, 24 fps,
# conform to How2Sign), --release-clean with T-c′ (its run.json release block, manifest clean-tok-core-v1), and
# --require-listed-tokenizer (T-c′ must be in RELEASE_CLEAN_TOKENIZERS; REQUIRE_LISTED=0 lifts it for a smoke only).
# SMOKE=1: 300 steps into a -smoke run. DRY_RUN=1: print the trainer command and exit (no store, no data; tests).
# PRIOR-DONE at the end.
set -uo pipefail
ACQ=acquisition/2026-10-17-v1
MIX=${MIX:-$ACQ/derived/clean-retrain-s2/clean-prior-core-v1/manifest.json}
MSHA=${MSHA:-6548426986dfaf644a6d9c2fb138230a9cb03e9757526af77aaa62d90b294584}   # clean-prior-core-v1, no val partition
TMSHA=22a79baacd04eb5a5805c75990c2a23f66982c0c54be9275b8396500261f79bd           # clean-tok-core-v1: T-c′'s own manifest
TOKKEY=training-runs/tokens-rvq-clean-s1b-d2c/checkpoints/step-00002000.pt
TSHA=1e0b9e6b243ebacd49d52ebf882270606a27a1094341246613b368097a326f94               # T-c′ (stage 1b verdict b7d77018…)
LEG=${LEG:?LEG=l11c or LEG=f12}
RUN=${PRUN:-tokens-rvq-clean-s2b-p0-$LEG}
case "$LEG" in
  l11c) STEPS=20000; SCHED=60000; WEIGHT=60; INIT=() ;;
  f12)  STEPS=${F12_STEPS:-21000}; SCHED=$STEPS; WEIGHT=3
        [ "$STEPS" = 21000 ] || [ "$STEPS" = 60000 ] || { echo "F12_STEPS must be 21000 or 60000"; exit 1; }
        INITKEY=${INIT_KEY:-training-runs/tokens-rvq-clean-s2b-p0-l11c/checkpoints/step-00020000.pt}
        INIT=(--init-key "$INITKEY" --init-sha256 "${INIT_SHA:?INIT_SHA: the l11c leg step 20000 checkpoint SHA-256}") ;;
  *) echo "unknown LEG $LEG"; exit 1 ;;
esac
EVERY=1000
if [ "${SMOKE:-0}" = 1 ]; then RUN=$RUN-smoke STEPS=300 SCHED=300 EVERY=100; fi
LISTED=(--require-listed-tokenizer)
if [ "${REQUIRE_LISTED:-1}" = 0 ]; then
  [ "${SMOKE:-0}" = 1 ] || { echo "REQUIRE_LISTED=0 is for a smoke only"; exit 1; }
  LISTED=()
fi
CMD=(python scripts/train_motion_tokens.py --architecture rvq --stage prior --run "$RUN" --release-clean ${LISTED[@]+"${LISTED[@]}"}
  --manifest-key "$MIX" --manifest-sha256 "$MSHA" --tokenizer-key "$TOKKEY" --tokenizer-sha256 "$TSHA"
  --tokenizer-manifest-sha256 "$TMSHA" ${INIT[@]+"${INIT[@]}"} --fps 24 --conform-to-corpus how2sign-two-view-text-v1
  --steps "$STEPS" --schedule-steps "$SCHED" --lr 3e-4 --warmup 1000 --batch-size 64 --d-model 384 --feedforward 1536
  --token-layers 6 --depth-layers 2 --text-layers 4 --locus-conditioning --history-dropout 0.5 --history-stages 1
  --part-valid-loss --corpus-weight asllvd-text-v1=$WEIGHT --corpus-weight rit-text-r6=$WEIGHT
  --val-every $EVERY --val-batches 32 --checkpoint-every $((EVERY * 2)) --patience 0 --workers 10
  --cache-bytes 107374182400 --seed 1)
if [ "${DRY_RUN:-0}" = 1 ]; then printf '%s\n' "${CMD[@]}"; exit 0; fi
source /root/r2env.sh
export PATH=/root/venv/bin:$PATH OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8
cd /root/work/Sign-Translator
sha() { python -c "import os,sys,hashlib; from signtranslator.data.text_motion_dataset import R2Store; print(hashlib.sha256(R2Store(os.environ).get(sys.argv[1])).hexdigest())" "$1"; }
upload() { python -c "import os,sys; from signtranslator.data.text_motion_dataset import R2Store; R2Store(os.environ).put(sys.argv[1], open(sys.argv[2],'rb').read())" "$1" "$2" || true; }
[ "$(sha "$MIX")" = "$MSHA" ] || { echo "mix SHA mismatch"; echo PRIOR-DONE; exit 1; }
[ "$(sha "$TOKKEY")" = "$TSHA" ] || { echo "tokenizer SHA mismatch"; echo PRIOR-DONE; exit 1; }
python scripts/prefetch_cache.py "$MIX" || { echo "states missing or not matching the manifest"; echo PRIOR-DONE; exit 1; }
echo "STAGE prior $RUN leg $LEG steps $STEPS schedule $SCHED $(date -u)"
"${CMD[@]}" > /root/stage-prior-$RUN.log 2>&1
s=$?; tail -3 /root/stage-prior-$RUN.log; upload "training-runs/$RUN/stage-prior.log" "/root/stage-prior-$RUN.log"
[ $s = 0 ] || echo "FAILED prior $RUN (status $s)"
echo PRIOR-DONE
exit $s
