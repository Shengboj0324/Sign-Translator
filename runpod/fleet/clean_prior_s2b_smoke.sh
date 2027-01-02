#!/usr/bin/env bash
# clean_prior_s2b_smoke.sh — stage 2b's end-to-end smoke on the declaring bundle (rule section 7, C0): the training chain
# at 300 steps per leg (checks reported, never stopping), then every phase of the read on 3 items with the smoke leg 2
# as C, draw 999. SMOKE_STAMP names the smoke's runs and prefix. SMOKE-DONE <status> at the end.
set -uo pipefail
cd /root/work/Sign-Translator
source /root/r2env.sh
export PATH=/root/venv/bin:$PATH
ST=${SMOKE_STAMP:?SMOKE_STAMP}
SMOKE=1 SMOKE_STAMP=$ST bash runpod/fleet/clean_prior_s2b_chain.sh
s=$?; [ $s = 0 ] || { echo "SMOKE-DONE chain $s"; exit 1; }
CK=training-runs/tokens-rvq-clean-s2b-p0-f12-$ST-smoke/checkpoints/step-00000300.pt
CSHA=$(python -c "import os,sys,hashlib; from signtranslator.data.text_motion_dataset import R2Store; print(hashlib.sha256(R2Store(os.environ).get(sys.argv[1])).hexdigest())" $CK)
run() { SMOKE=3 SMOKE_STAMP=$ST C_KEY=$CK C_SHA256=$CSHA "$@" bash runpod/fleet/clean_prior_s2b_read.sh | tail -3; }
run env S2_PHASE=entries || exit 1
for a in W C; do run env S2_PHASE=references S2_ARM=$a; run env S2_PHASE=words S2_ARM=$a; done
run env S2_PHASE=sentences S2_DRAW=999
run env S2_PHASE=verdict
python -c "import os,sys,json; from signtranslator.data.text_motion_dataset import R2Store; v=json.loads(R2Store(os.environ).get(sys.argv[1])); c=v['conditions']; print('SMOKE verdict', json.dumps(v['verdict']), 'canary', c.get('canaries_pass'), 'leg_rule', c['pin_checks'].get('leg_rule')); sys.exit(0 if c['pin_checks'].get('leg_rule') is True and c.get('pins_pass') is True else 1)" \
  acquisition/2026-10-17-v1/youtube-asl-v1/round20/clean-prior-s2b/smoke/$ST/verdict.json || { echo "SMOKE-DONE verdict missing, leg rule not recorded, or a pin failed"; exit 1; }
echo "SMOKE-DONE 0"
