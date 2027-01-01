#!/usr/bin/env bash
# clean_tok_s1.sh — clean retrain stage 1 on one L40S pod (rule: reports/clean_retrain_stage1_rule.md; report:
# reports/clean_retrain_stage1.md). d2's recipe with only the data changed:
#   A. s8c: the s8 recipe from scratch on clean-tok-core-v1 (40000 steps, lr 3e-4, warmup 1000, patience 5);
#   B. d2c: the d2 recipe warm-started from s8c's best checkpoint (lr 1.5e-4 cosine over 60000, warmup 500, patience
#      10, codebooks follow the lr, head velocity 0.3, How2Sign x2);
#   C. the stop/go read (clean_tok_check.py read) of d2c's best checkpoint against d2, and the verdict.
# Both training stages run with --release-clean. Every output is write-once under derived/clean-retrain-s1/.
# S1_SMOKE=1: toy step counts into -smoke runs, a 16-clip c02-train read and a smoke verdict (never a verdict).
# Timeouts bound the cost (declared): A 7 h, B 4 h, C 1.5 h. S1-DONE at the end.
set -uo pipefail
source /root/r2env.sh
export PATH=/root/venv/bin:$PATH OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8
cd /root/work/Sign-Translator
uv pip install -q 'transformers>=4.40,<5' sentencepiece   # instrument v1 is a T5 model (as round3d_tokenizer.sh)
sha() { python -c "import os,sys,hashlib; from signtranslator.data.text_motion_dataset import R2Store; print(hashlib.sha256(R2Store(os.environ).get(sys.argv[1])).hexdigest())" "$1"; }
best() { python -c "import os,sys,json; from signtranslator.data.text_motion_dataset import R2Store; print(json.loads(R2Store(os.environ).get('training-runs/'+sys.argv[1]+'/best.json'))['checkpoint_key'])" "$1"; }
upload() { python -c "import os,sys; from signtranslator.data.text_motion_dataset import R2Store; R2Store(os.environ).put(sys.argv[1], open(sys.argv[2],'rb').read())" "$1" "$2" || true; }
exists() { python -c "import os,sys; from signtranslator.data.text_motion_dataset import R2Store; sys.exit(0 if R2Store(os.environ).exists(sys.argv[1]) else 1)" "$1"; }
stage() { local run=$1 name=$2 limit=$3; shift 3; echo "STAGE $name $run $(date -u)"; timeout "$limit" "$@" > "/root/stage-$name-$run.log" 2>&1; local s=$?
  tail -3 "/root/stage-$name-$run.log"; upload "training-runs/$run/stage-$name.log" "/root/stage-$name-$run.log"
  [ $s = 0 ] || echo "FAILED $name $run (status $s)"; return $s; }
P=acquisition/2026-10-17-v1/derived/clean-retrain-s1
MIX=$P/clean-tok-core-v1/manifest.json
MSHA=22a79baacd04eb5a5805c75990c2a23f66982c0c54be9275b8396500261f79bd
[ "$(sha $MIX)" = $MSHA ] || { echo "clean mix SHA mismatch"; echo S1-DONE; exit 1; }
if [ "${S1_SMOKE:-0}" = 1 ]; then
  SFX=-smoke S8_STEPS=200 D2_STEPS=200 EVERY=100 READ="--smoke-train 16" VERDICT="--smoke" OUT=$P/check-smoke-$(date -u +%Y%m%dT%H%M%SZ)
else
  SFX= S8_STEPS=40000 D2_STEPS=60000 EVERY=1000 READ="" VERDICT="" OUT=$P/check
fi
exists $OUT/read.json && { echo "$OUT/read.json exists (write-once)"; echo S1-DONE; exit 1; }
python scripts/prefetch_cache.py $MIX || { echo "states missing or not matching the manifest"; echo S1-DONE; exit 1; }
COMMON="--architecture rvq --stage tokenizer --manifest-key $MIX --manifest-sha256 $MSHA --fps 24 \
  --conform-to-corpus how2sign-two-view-text-v1 --hidden 512 --code-dim 128 --codebook 512 --stages 8 --down-layers 0 \
  --base-blocks 4 --batch-size 64 --val-every $EVERY --val-batches 32 --checkpoint-every $((EVERY * 2)) --workers 10 \
  --cache-bytes 107374182400 --release-clean"
# A. s8c (s8's args: training-runs/tokens-rvq-d0b-r3c-s8/run.json)
R8=tokens-rvq-clean-s1-s8c$SFX
stage $R8 tokenizer 7h python scripts/train_motion_tokens.py $COMMON --run $R8 --steps $S8_STEPS --lr 3e-4 --warmup 1000 \
  --patience 5 || { echo S1-DONE; exit 1; }
K8=$(best $R8); S8=$(sha "$K8"); echo "s8c best $K8 $S8"
# B. d2c (d2's args: training-runs/tokens-rvq-d0b-r3d-d2/run.json)
R2=tokens-rvq-clean-s1-d2c$SFX
stage $R2 tokenizer 4h python scripts/train_motion_tokens.py $COMMON --run $R2 --steps $D2_STEPS --lr 1.5e-4 --warmup 500 \
  --patience 10 --codebook-follows-lr --quantizer-dropout 0.5 --velocity-weight head_rotation=0.3 \
  --velocity-weight head_translation=0.3 --corpus-weight how2sign-two-view-text-v1=2 --init-key "$K8" --init-sha256 "$S8" \
  || { echo S1-DONE; exit 1; }
K2=$(best $R2); S2=$(sha "$K2"); echo "d2c best $K2 $S2"
# C. the stop/go read and the verdict
stage $R2 check-read 90m python scripts/clean_tok_check.py read --clean-key "$K2" --clean-sha256 "$S2" \
  --out-dir /root/clean-check$SFX --device cuda --instrument-cache /root/instrument-cache --upload-key $OUT/read.json $READ \
  || { echo S1-DONE; exit 1; }
stage $R2 check-verdict 20m python scripts/clean_tok_check.py verdict --read-key $OUT/read.json --output-key $OUT/verdict.json \
  $VERDICT || { echo S1-DONE; exit 1; }
cat /root/stage-check-verdict-$R2.log | head -c 4000
echo "S1-VERDICT-KEY $OUT/verdict.json"
echo S1-DONE
