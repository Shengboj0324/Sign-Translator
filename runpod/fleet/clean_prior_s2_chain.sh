#!/usr/bin/env bash
# clean_prior_s2_chain.sh — clean retrain stage 2's training chain on one pod (reports/clean_retrain_stage2_rule.md
# sections 6 and 7): leg 1 (L11c leg, 20k of a 60k schedule), then C1 (step 10000) and C2 (step 20000, with leg 1's
# health), then leg 2 (F12 leg, 21k) only if all pass. C1 is read after leg 1 finishes, from its step-10000
# checkpoint (rule section 7); a C1 stop still stops the chain before leg 2.
# SMOKE=1 SMOKE_STAMP=<stamp>: 300-step legs under -smoke runs, the checks run and are reported but never stop the chain.
# Needs S2_DECLARED (the rule's SHA-256) for a full run. CHAIN-DONE <status> at the end (0 done, 3 stopped by a check).
set -uo pipefail
cd /root/work/Sign-Translator
source /root/r2env.sh
export PATH=/root/venv/bin:$PATH
ACQ=acquisition/2026-10-17-v1
MIX=$ACQ/derived/clean-retrain-s2/clean-prior-core-v1/manifest.json
MSHA=6548426986dfaf644a6d9c2fb138230a9cb03e9757526af77aaa62d90b294584
GAINS=body=1.1431,left_hand=1.1536,right_hand=1.127
done_() { echo "CHAIN-DONE $1"; exit "$1"; }
sha() { python -c "import os,sys,hashlib; from signtranslator.data.text_motion_dataset import R2Store; print(hashlib.sha256(R2Store(os.environ).get(sys.argv[1])).hexdigest())" "$1"; }
if [ "${SMOKE:-0}" = 1 ]; then
  ST=${SMOKE_STAMP:?SMOKE_STAMP}; L1=tokens-rvq-clean-s2-p0-l11c-$ST; L2=tokens-rvq-clean-s2-p0-f12-$ST
  CHK=$ACQ/youtube-asl-v1/round20/clean-prior-s2/smoke/$ST/checks; S1=300; S2=300; NW=3; STRICT=0
else
  [ -n "${S2_DECLARED:-}" ] && [ "$(sha256sum reports/clean_retrain_stage2_rule.md | cut -d' ' -f1)" = "$S2_DECLARED" ] \
    && grep -q '^Declared [0-9-]* [0-9:]* UTC' reports/clean_retrain_stage2_rule.md || { echo "no declared rule"; done_ 1; }
  L1=tokens-rvq-clean-s2-p0-l11c; L2=tokens-rvq-clean-s2-p0-f12
  CHK=$ACQ/youtube-asl-v1/round20/clean-prior-s2/checks; S1=10000; S2=20000; NW=60; STRICT=1
fi
PRUN=$L1 LEG=l11c bash runpod/fleet/clean_prior_s2.sh || { echo "leg 1 failed"; done_ 1; }
[ "${SMOKE:-0}" = 1 ] && L1=$L1-smoke
WL=$(python -c "import json; print(','.join(w['label'] for w in json.load(open('reports/clean_retrain_s2_c1c2_words.json'))['words']))")
stop=0
for pair in "c1:$S1" "c2:$S2"; do
  c=${pair%%:*}; st=${pair#*:}
  key=training-runs/$L1/checkpoints/step-$(printf %08d $st).pt
  python scripts/clean_prior_s2_exposure.py --checkpoint-key "$key" --mix-key $MIX --mix-sha256 $MSHA --corpus asllvd-text-v1 \
    --corpus rit-text-r6 --words $NW --word-list "$WL" --gains $GAINS --output-key $CHK/exposure-$c-step$st.json \
    > /root/exposure-$c.log 2>&1 || { tail -5 /root/exposure-$c.log; echo "exposure $c failed"; done_ 1; }
  python scripts/clean_prior_s2_checks.py words --exposure $CHK/exposure-$c-step$st.json --check $c --output-key $CHK/$c.json
  s=$?; [ $s = 3 ] && stop=1; [ $s != 0 ] && [ $s != 3 ] && done_ 1
done
python scripts/clean_prior_s2_checks.py health --run $L1 --upto $S2 --output-key $CHK/health.json
s=$?; [ $s = 3 ] && stop=1; [ $s != 0 ] && [ $s != 3 ] && done_ 1
if [ $stop = 1 ] && [ $STRICT = 1 ]; then echo "STOP: a checkpoint condition failed (C1/C2/health); no leg 2"; done_ 3; fi
INIT=training-runs/$L1/checkpoints/step-$(printf %08d $S2).pt
INIT_KEY=$INIT INIT_SHA=$(sha $INIT) PRUN=$L2 LEG=f12 bash runpod/fleet/clean_prior_s2.sh || { echo "leg 2 failed"; done_ 1; }
done_ 0
