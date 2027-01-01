#!/usr/bin/env bash
# clean_tok_s1.sh — clean retrain stage 1 on one L40S pod (rule: reports/clean_retrain_stage1_rule.md; report:
# reports/clean_retrain_stage1.md). d2's recipe with only the data changed:
#   A. s8c: the s8 recipe from scratch on clean-tok-core-v1 (40000 steps, lr 3e-4, warmup 1000, patience 5);
#   B. d2c: the d2 recipe warm-started from s8c's best checkpoint (lr 1.5e-4 cosine over 60000, warmup 500, patience
#      10, codebooks follow the lr, head velocity 0.3, How2Sign x2);
#   C. the stop/go read (clean_tok_check.py read) of d2c's best checkpoint against d2, and the verdict.
# Both training stages run with --release-clean. Every output is write-once under derived/clean-retrain-s1/.
# A finished stage writes <OUT>/stage-<A|B>.json (its best key and SHA-256), write-once; a rerun (after a pod loss or a
# crash) never re-enters a finished stage, so a finished stage's checkpoint cannot move; with stage B done and no read,
# a rerun reads the recorded checkpoint only. A stage that hits its timeout ends the job with no verdict (rule 7.3).
# S1_SMOKE=1: toy step counts into fresh -smoke-<time> runs, a 16-clip c02-train read and a smoke verdict (never a verdict).
# Timeouts bound the cost (declared): A 7 h, B 4 h, C 90 min + 20 min. S1-DONE at the end.
set -uo pipefail
source /root/r2env.sh
export PATH=/root/venv/bin:$PATH OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8
cd /root/work/Sign-Translator
uv pip install -q 'transformers>=4.40,<5' sentencepiece   # instrument v1 is a T5 model (as round3d_tokenizer.sh)
sha() { python -c "import os,sys,hashlib; from signtranslator.data.text_motion_dataset import R2Store; print(hashlib.sha256(R2Store(os.environ).get(sys.argv[1])).hexdigest())" "$1"; }
best() { python -c "import os,sys,json; from signtranslator.data.text_motion_dataset import R2Store; print(json.loads(R2Store(os.environ).get('training-runs/'+sys.argv[1]+'/best.json'))['checkpoint_key'])" "$1"; }
upload() { python -c "import os,sys; from signtranslator.data.text_motion_dataset import R2Store; R2Store(os.environ).put(sys.argv[1], open(sys.argv[2],'rb').read())" "$1" "$2" || true; }
exists() { python -c "import os,sys; from signtranslator.data.text_motion_dataset import R2Store; sys.exit(0 if R2Store(os.environ).exists(sys.argv[1]) else 1)" "$1"; }
field() { python -c "import os,sys,json; from signtranslator.data.text_motion_dataset import R2Store; print(json.loads(R2Store(os.environ).get(sys.argv[1]))[sys.argv[2]])" "$1" "$2"; }
mark_once() { python -c "
import os, sys, json
from signtranslator.data.text_motion_dataset import R2Store
s = R2Store(os.environ)
if s.exists(sys.argv[1]): sys.exit('marker exists (write-once): ' + sys.argv[1])
s.put(sys.argv[1], json.dumps(dict(run=sys.argv[2], key=sys.argv[3], sha256=sys.argv[4]), sort_keys=True).encode())" "$@"; }
mark() { for a in 1 2 3 4 5; do mark_once "$@" && exists "$1" && return 0; exists "$1" && return 1; sleep $((10 * a)); done; return 1; }
# a stage whose run finished (its uploaded stage log ends in an early stop or its last step) but has no marker (the pod
# died between the stage and its marker): the job marks it from the run's best.json instead of resuming the run
finished() { python -c "
import os, sys, json
from signtranslator.data.text_motion_dataset import R2Store
s = R2Store(os.environ); key = 'training-runs/' + sys.argv[1] + '/stage-tokenizer.log'
text = s.get(key).decode(errors='replace') if s.exists(key) else ''
sys.exit(0 if ('\"early_stop\": true' in text or '{\"step\": ' + sys.argv[2] + ', \"val/' in text) else 1)" "$1" "$2"; }
stage() { local run=$1 name=$2 limit=$3; shift 3; echo "STAGE $name $run $(date -u)"; timeout "$limit" "$@" > "/root/stage-$name-$run.log" 2>&1; local s=$?
  tail -3 "/root/stage-$name-$run.log"; upload "training-runs/$run/stage-$name.log" "/root/stage-$name-$run.log"
  if [ $s = 124 ]; then echo "TIMEOUT $name $run after $limit: the job ends with no verdict (rule 7.3)"
    mark "$OUT/timeout-$name-$run.json" "$run" "timeout" "$limit" || true; fi
  [ $s = 0 ] || echo "FAILED $name $run (status $s)"; return $s; }
nonempty() { [ -n "$2" ] || { echo "empty $1: refusing to continue"; echo S1-DONE; exit 1; }; }
P=acquisition/2026-10-17-v1/derived/clean-retrain-s1
MIX=$P/clean-tok-core-v1/manifest.json
MSHA=22a79baacd04eb5a5805c75990c2a23f66982c0c54be9275b8396500261f79bd
[ "$(sha $MIX)" = $MSHA ] || { echo "clean mix SHA mismatch"; echo S1-DONE; exit 1; }
if [ "${S1_SMOKE:-0}" = 1 ]; then
  T=$(date -u +%Y%m%dT%H%M%SZ)
  SFX=-smoke-$T S8_STEPS=200 D2_STEPS=200 EVERY=100 READ="--smoke-train 16" VERDICT="--smoke" OUT=$P/check-smoke-$T
else
  SFX= S8_STEPS=40000 D2_STEPS=60000 EVERY=1000 READ="" VERDICT="" OUT=$P/check
fi
exists $OUT/verdict.json && { echo "$OUT/verdict.json exists: nothing to do (write-once)"; echo S1-DONE; exit 1; }
python -c "
import os, sys
from signtranslator.data.text_motion_dataset import R2Store
t = [k for k in R2Store(os.environ).list(sys.argv[1] + '/') if '/timeout-' in k]
sys.exit('a stage timed out earlier (final, rule 7.3): ' + ', '.join(t) if t else 0)" $OUT || { echo S1-DONE; exit 1; }
python scripts/prefetch_cache.py $MIX || { echo "states missing or not matching the manifest"; echo S1-DONE; exit 1; }
COMMON="--architecture rvq --stage tokenizer --manifest-key $MIX --manifest-sha256 $MSHA --fps 24 \
  --conform-to-corpus how2sign-two-view-text-v1 --hidden 512 --code-dim 128 --codebook 512 --stages 8 --down-layers 0 \
  --base-blocks 4 --batch-size 64 --val-every $EVERY --val-batches 32 --checkpoint-every $((EVERY * 2)) --workers 10 \
  --cache-bytes 107374182400 --release-clean"
# A. s8c (s8's args: training-runs/tokens-rvq-d0b-r3c-s8/run.json)
R8=tokens-rvq-clean-s1-s8c$SFX
if exists $OUT/stage-A.json; then
  K8=$(field $OUT/stage-A.json key); S8=$(field $OUT/stage-A.json sha256); echo "stage A done earlier: $K8 $S8"
  nonempty "s8c key from its marker" "$K8"; nonempty "s8c SHA from its marker" "$S8"
elif finished $R8 $S8_STEPS; then
  K8=$(best $R8); nonempty "s8c best key" "$K8"; S8=$(sha "$K8"); nonempty "s8c SHA" "$S8"
  echo "stage A finished earlier without its marker: marking $K8"; mark $OUT/stage-A.json $R8 "$K8" "$S8" || { echo S1-DONE; exit 1; }
else
  stage $R8 tokenizer 7h python scripts/train_motion_tokens.py $COMMON --run $R8 --steps $S8_STEPS --lr 3e-4 --warmup 1000 \
    --patience 5 || { echo S1-DONE; exit 1; }
  K8=$(best $R8); nonempty "s8c best key" "$K8"; S8=$(sha "$K8"); nonempty "s8c SHA" "$S8"
  mark $OUT/stage-A.json $R8 "$K8" "$S8" || { echo S1-DONE; exit 1; }
fi
echo "s8c best $K8 $S8"
# B. d2c (d2's args: training-runs/tokens-rvq-d0b-r3d-d2/run.json)
R2=tokens-rvq-clean-s1-d2c$SFX
if exists $OUT/stage-B.json; then
  K2=$(field $OUT/stage-B.json key); S2=$(field $OUT/stage-B.json sha256); echo "stage B done earlier: $K2 $S2"
  nonempty "d2c key from its marker" "$K2"; nonempty "d2c SHA from its marker" "$S2"
elif finished $R2 $D2_STEPS; then
  K2=$(best $R2); nonempty "d2c best key" "$K2"; S2=$(sha "$K2"); nonempty "d2c SHA" "$S2"
  echo "stage B finished earlier without its marker: marking $K2"; mark $OUT/stage-B.json $R2 "$K2" "$S2" || { echo S1-DONE; exit 1; }
else
  stage $R2 tokenizer 4h python scripts/train_motion_tokens.py $COMMON --run $R2 --steps $D2_STEPS --lr 1.5e-4 --warmup 500 \
    --patience 10 --codebook-follows-lr --quantizer-dropout 0.5 --velocity-weight head_rotation=0.3 \
    --velocity-weight head_translation=0.3 --corpus-weight how2sign-two-view-text-v1=2 --init-key "$K8" --init-sha256 "$S8" \
    || { echo S1-DONE; exit 1; }
  K2=$(best $R2); nonempty "d2c best key" "$K2"; S2=$(sha "$K2"); nonempty "d2c SHA" "$S2"
  mark $OUT/stage-B.json $R2 "$K2" "$S2" || { echo S1-DONE; exit 1; }
fi
echo "d2c best $K2 $S2"
# C. the stop/go read (once; a read that exists is never redone) and the verdict
if ! exists $OUT/read.json; then
  stage $R2 check-read 90m python scripts/clean_tok_check.py read --clean-key "$K2" --clean-sha256 "$S2" \
    --out-dir /root/clean-check$SFX-$(date -u +%Y%m%dT%H%M%SZ) --device cuda --instrument-cache /root/instrument-cache --upload-key $OUT/read.json $READ \
    || { echo S1-DONE; exit 1; }
fi
stage $R2 check-verdict 20m python scripts/clean_tok_check.py verdict --read-key $OUT/read.json --output-key $OUT/verdict.json \
  $VERDICT || { echo S1-DONE; exit 1; }
head -c 6000 /root/stage-check-verdict-$R2.log
echo "S1-VERDICT-KEY $OUT/verdict.json"
echo S1-DONE
