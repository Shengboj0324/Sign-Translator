#!/usr/bin/env bash
# clean_tok_s1b.sh — clean retrain stage 1b on one L40S pod (rule: reports/clean_retrain_stage1b_rule.md; report:
# reports/clean_retrain_stage1b.md). No new stage A: d2c' is d2's stage B warm-started from stage 1's s8c best checkpoint
# (86bb44d3...), on the same clean mix, with the stability guards:
#   B. d2c': lr 1.5e-4 cosine over 60000, warmup 500, patience 10, codebooks follow the lr, head velocity 0.3, How2Sign
#      x2 (d2's arguments) + --defer-codebook-updates --skip-grad-spikes 8 --skip-commitment-spikes 20
#      --codebook-write-cap 10; bounded at 3 h of wall time over all attempts: at the bound, at the trainer's divergence
#      stop or at the trainer's non-finite-loss refusal, training ends and selection proceeds (rule 8.3);
#   S. selection: the health of every validated checkpoint (clean_tok_s1b_check.py select); the best validation loss
#      among the healthy ones; none healthy: the verdict is STOP;
#   C. the read of the selected checkpoint against d2 and the verdict.
# Every output is write-once under derived/clean-retrain-s1b/. S1B_SMOKE=1: 200 steps into a fresh -smoke-<time> run, a
# smoke selection, a 16-clip training read and a smoke verdict (never a verdict). S1B-DONE at the end.
set -uo pipefail
source /root/r2env.sh
export PATH=/root/venv/bin:$PATH OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8
cd /root/work/Sign-Translator
uv pip install -q 'transformers>=4.40,<5' sentencepiece   # instrument v1 is a T5 model (as clean_tok_s1.sh)
sha() { python -c "import os,sys,hashlib; from signtranslator.data.text_motion_dataset import R2Store; print(hashlib.sha256(R2Store(os.environ).get(sys.argv[1])).hexdigest())" "$1"; }
upload() { python -c "import os,sys; from signtranslator.data.text_motion_dataset import R2Store; R2Store(os.environ).put(sys.argv[1], open(sys.argv[2],'rb').read())" "$1" "$2" || true; }
exists() { python -c "import os,sys; from signtranslator.data.text_motion_dataset import R2Store; sys.exit(0 if R2Store(os.environ).exists(sys.argv[1]) else 1)" "$1"; }
field() { python -c "import os,sys,json; from signtranslator.data.text_motion_dataset import R2Store; print(json.loads(R2Store(os.environ).get(sys.argv[1])).get(sys.argv[2]) or '')" "$1" "$2"; }
mark_once() { python -c "
import os, sys, json
from signtranslator.data.text_motion_dataset import R2Store
s = R2Store(os.environ)
if s.exists(sys.argv[1]): sys.exit('marker exists (write-once): ' + sys.argv[1])
from signtranslator.eval import provenance
digest = provenance.code_digest(extra_files=('runpod/fleet/clean_tok_s1b.sh', 'reports/clean_retrain_stage1b_rule.md'))
s.put(sys.argv[1], json.dumps(dict(run=sys.argv[2], end=sys.argv[3], detail=sys.argv[4], code_digest=digest),
                              sort_keys=True).encode())" "$@"; }
mark() { for a in 1 2 3 4 5; do mark_once "$@" && exists "$1" && return 0; exists "$1" && return 1; sleep $((10 * a)); done; return 1; }
P=acquisition/2026-10-17-v1/derived/clean-retrain-s1b
MIX=acquisition/2026-10-17-v1/derived/clean-retrain-s1/clean-tok-core-v1/manifest.json
MSHA=22a79baacd04eb5a5805c75990c2a23f66982c0c54be9275b8396500261f79bd
S8K=training-runs/tokens-rvq-clean-s1-s8c/checkpoints/step-00022000.pt
S8S=86bb44d3c692e0d998121294eeb8c5a322fa86e1f7d95ae3ad20f351d329b091
[ "$(sha $MIX)" = $MSHA ] || { echo "clean mix SHA mismatch"; echo S1B-DONE; exit 1; }
[ "$(sha $S8K)" = $S8S ] || { echo "s8c SHA mismatch"; echo S1B-DONE; exit 1; }
if [ "${S1B_SMOKE:-0}" = 1 ]; then
  T=$(date -u +%Y%m%dT%H%M%SZ)
  R=tokens-rvq-clean-s1b-d2c-smoke-$T STEPS=200 EVERY=100 BOUND=1200 READ="--smoke-train 16" SMOKE="--smoke" OUT=$P/check-smoke-$T
else
  R=tokens-rvq-clean-s1b-d2c STEPS=60000 EVERY=1000 BOUND=10800 READ="" SMOKE="" OUT=$P/check
fi
exists $OUT/verdict.json && { echo "$OUT/verdict.json exists: nothing to do (write-once)"; echo S1B-DONE; exit 1; }
python scripts/prefetch_cache.py $MIX || { echo "states missing or not matching the manifest"; echo S1B-DONE; exit 1; }
# B. d2c' (d2's stage-B arguments + the guards; init s8c's best)
if exists $OUT/stage-B.json; then
  echo "stage B done earlier: $(field $OUT/stage-B.json end) $(field $OUT/stage-B.json detail)"
else
  # the bound is cumulative over attempts (rule 8.3): the first attempt records its start; a rerun gets the rest
  exists $OUT/stage-B-start.json || python -c "
import os, sys, json, time
from signtranslator.data.text_motion_dataset import R2Store
R2Store(os.environ).put(sys.argv[1], json.dumps(dict(start=int(time.time()))).encode())" $OUT/stage-B-start.json
  START=$(field $OUT/stage-B-start.json start); LEFT=$(( BOUND - ($(date -u +%s) - START) ))
  echo "STAGE B $R $(date -u), ${LEFT}s of the ${BOUND}s bound left"
  [ $LEFT -gt 60 ] || LEFT=1
  timeout ${LEFT}s python scripts/train_motion_tokens.py --architecture rvq --stage tokenizer --manifest-key $MIX \
    --manifest-sha256 $MSHA --fps 24 --conform-to-corpus how2sign-two-view-text-v1 --hidden 512 --code-dim 128 \
    --codebook 512 --stages 8 --down-layers 0 --base-blocks 4 --batch-size 64 --val-every $EVERY --val-batches 32 \
    --checkpoint-every $((EVERY * 2)) --workers 10 --cache-bytes 107374182400 --release-clean --run $R --steps $STEPS \
    --lr 1.5e-4 --warmup 500 --patience 10 --codebook-follows-lr --quantizer-dropout 0.5 \
    --velocity-weight head_rotation=0.3 --velocity-weight head_translation=0.3 \
    --corpus-weight how2sign-two-view-text-v1=2 --init-key $S8K --init-sha256 $S8S \
    --defer-codebook-updates --skip-grad-spikes 8 --skip-commitment-spikes 20 --codebook-write-cap 10 \
    > /root/stage-B-$R.log 2>&1
  s=$?
  tail -3 /root/stage-B-$R.log; upload "training-runs/$R/stage-tokenizer.log" "/root/stage-B-$R.log"
  if [ $s = 0 ]; then END=finished
  elif [ $s = 124 ]; then END=time-bound        # rule 8.3: training ends at the bound; selection proceeds
  elif grep -qE "the run is diverging|non-finite loss at step" /root/stage-B-$R.log; then END=diverged
  else echo "FAILED stage B (status $s): the job ends with no verdict (a pod loss or crash may be rerun, rule 7)"
    echo S1B-DONE; exit 1; fi
  mark $OUT/stage-B.json $R $END "status $s, $(grep -c '"step"' /root/stage-B-$R.log) log lines" || { echo S1B-DONE; exit 1; }
  echo "stage B ended: $END (status $s)"
fi
# S. selection (once)
if ! exists $OUT/selection.json; then
  timeout 60m python scripts/clean_tok_s1b_check.py select --run $R --output-key $OUT/selection.json --device cuda \
    $SMOKE > /root/stage-select-$R.log 2>&1; s=$?
  tail -5 /root/stage-select-$R.log; upload "training-runs/$R/stage-select.log" "/root/stage-select-$R.log"
  [ $s = 0 ] || { echo "FAILED selection (status $s)"; echo S1B-DONE; exit 1; }
fi
SEL=X; for a in 1 2 3; do SEL=$(field $OUT/selection.json selected) && break; SEL=X; sleep 15; done   # never skip the read on a transient R2 error
[ "$SEL" != X ] || { echo "cannot read $OUT/selection.json"; echo S1B-DONE; exit 1; }
# C. the read (once) and the verdict
if [ -n "$SEL" ] && [ "$SEL" != "None" ] && ! exists $OUT/read.json; then
  timeout 90m python scripts/clean_tok_s1b_check.py read --selection-key $OUT/selection.json \
    --out-dir /root/s1b-check-$(date -u +%Y%m%dT%H%M%SZ) --device cuda --instrument-cache /root/instrument-cache \
    --upload-key $OUT/read.json $READ > /root/stage-read-$R.log 2>&1; s=$?
  tail -5 /root/stage-read-$R.log; upload "training-runs/$R/stage-read.log" "/root/stage-read-$R.log"
  [ $s = 0 ] || { echo "FAILED read (status $s)"; echo S1B-DONE; exit 1; }
fi
RK=""; exists $OUT/read.json && RK="--read-key $OUT/read.json"
timeout 20m python scripts/clean_tok_s1b_check.py verdict --selection-key $OUT/selection.json $RK \
  --output-key $OUT/verdict.json $SMOKE > /root/stage-verdict-$R.log 2>&1; s=$?
upload "training-runs/$R/stage-verdict.log" "/root/stage-verdict-$R.log"
head -c 8000 /root/stage-verdict-$R.log
[ $s = 0 ] || { echo "FAILED verdict (status $s)"; echo S1B-DONE; exit 1; }
echo "S1B-VERDICT-KEY $OUT/verdict.json"
echo S1B-DONE
