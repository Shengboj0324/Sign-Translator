#!/usr/bin/env bash
# w5_variants.sh — W5 phase 2 on D20: the official composition form and three motion variants at predicted timing, read by
# instrument v1 (BLEU, likelihood) and recogniser v2 (spotting guard), then the declared verdict
# (reports/w5_variant_rule_DRAFT.md, scripts/w5_variant_verdict.py). Evaluation only: NOTHING TRAINS, nothing is generated
# (every word comes from the stored cache-w14b-r10, best of 16, gains on). PREPARED, NOT LAUNCHED.
#
#   [SMOKE=1] bash runpod/fleet/w5_variants.sh
#
# A full run refuses until W5_DECLARED below holds the plan commit that declares the stamped rule (a reviewed change of
# this file). One GPU pod (as the stored a10 read: L40S, transformers 4.57.6) runs, in order, each a write-once
# round15_compose_eval run and a --report-only merge under $OUT:
#   official  a10's own list (--core-margin 0.1). Its shard must reproduce the stored a10 shard on every clip
#             (round20_compare same-codes --whole-read): motion or plans differ -> ALERT, nothing else runs; only
#             main-form hypotheses differ (exit 3) -> ALERT logged and the run goes on (every arm is read on this pod).
#   v1        --core-margin 0
#   v2        --core-margin 0 --core-squeeze-cap 1.5
#   v3        --core-margin 0 --core-squeeze-cap 1.25
#   verdict   scripts/w5_variant_verdict.py on the four merged reports (full run only).
# SMOKE=1: the first 5 D20 clips, keys under $OUT/smoke/<UTC stamp>/, checked against the stored a10 shard's first 5;
# no verdict, and nothing decides on it. D20 only: no option reads C20, the reserve or How2Sign test.
# Ends with one line: W5-VARIANTS-DONE <0|1>. Any other way out prints ALERT and W5-VARIANTS-DONE 1.
set -uo pipefail
W5_DECLARED=""        # the plan commit of the stamped declaration; empty: a full run refuses
ENDED=""
done_line() { ENDED=1; echo "W5-VARIANTS-DONE $1"; }
die() { echo "ALERT $*"; done_line 1; exit 1; }
unexpected() { code=$?; if [ -z "$ENDED" ]; then echo "ALERT w5_variants stopped unexpectedly, exit $code"; done_line 1; exit 1; fi; }
trap unexpected EXIT
source /root/r2env.sh
cd /root/work/Sign-Translator
if [ -r /sys/fs/cgroup/cpu.max ]; then read Q P < /sys/fs/cgroup/cpu.max; [ "$Q" = max ] && Q=-1
else Q=$(cat /sys/fs/cgroup/cpu/cpu.cfs_quota_us 2>/dev/null || echo -1) P=$(cat /sys/fs/cgroup/cpu/cpu.cfs_period_us 2>/dev/null || echo 100000); fi
if [ "$Q" -gt 0 ]; then C=$(( Q / P )); else C=$(/root/venv/bin/python -c "import os; print(len(os.sched_getaffinity(0)))"); fi
T=${THREADS:-$C}
export PATH=/root/venv/bin:$PATH OMP_NUM_THREADS=$T MKL_NUM_THREADS=$T OPENBLAS_NUM_THREADS=$T
uv pip install -q 'transformers==4.57.6' sentencepiece || die "uv pip install failed"
sha() { python -c "import os,sys,hashlib; from signtranslator.data.text_motion_dataset import R2Store; print(hashlib.sha256(R2Store(os.environ).get(sys.argv[1])).hexdigest())" "$1"; }
exists() { python -c "import os,sys; from signtranslator.data.text_motion_dataset import R2Store; sys.exit(0 if R2Store(os.environ).exists(sys.argv[1]) else 1)" "$1"; }
pin() { [ "$(sha "$1")" = "$2" ] || die "$1 differs from its pin"; }

case ${SMOKE:-0} in 0|1) ;; *) die "SMOKE must be 0 or 1" ;; esac
[ -z "${SET:-}" ] || [ "$SET" = d20 ] || die "SET: this read is D20 only"
[ "${SMOKE:-0}" = 1 ] || [ -n "$W5_DECLARED" ] || die "a full run needs W5_DECLARED in this file: the rule is a draft"
DEV=cpu; command -v nvidia-smi >/dev/null && nvidia-smi -L >/dev/null 2>&1 && DEV=cuda
[ "$DEV" = cuda ] || [ "${SMOKE:-0}" = 1 ] || die "a full run needs a GPU, as the stored a10 read (DEV=$DEV)"
echo "W5 device $DEV $( [ "$DEV" = cuda ] && nvidia-smi -L 2>&1 | head -1), transformers $(python -c 'import transformers; print(transformers.__version__)')"

O=acquisition/2026-10-17-v1/youtube-asl-v1
A=$O/round20/phase-a
OUT=$O/round20/w5-variants
R10=$O/round10-mixed-v1/manifest.json; R10SHA=ccfd10b8961e95523ac7938c84261c89f22c8ae786af961908fbeba21fa5647a
D20=$O/round20/d20.json; D20SHA=d311703b748821822f65f8e65c5e6bd81422d5e16231171f0ab1ea54e185dabe
MODEL=42389ca48d48ac9923843557d66cd3e98c0faf0d5df54a3d5752ddb41f4e6f21      # the declared stage-2 model
IDX=$A/cache-w14b-r10/index.json; IDXSHA=d316d544b3a76099e6b5960a8c521ec57aa232f583379b09043b8ec17fc9756a
STORED=$A/a10-predicted-gains-r10-shard0.json; STOREDSHA=659b4f0050e19c0e27e5f924dc56f172ffe9d726330fc1246ebbe886b56cbc49
BT=training-runs/back-translator-kp2d-uwb-ft-v1; BTSHA=3db49bb084ed499bceffbbd93b83d6f62059da0d6727369c9472b029668b0dba
BTCK=$BT/checkpoints/step-00009000.pt; BTCKSHA=2e3ded3fa5524371bdf0986c515ebdfffadb8040cb6cf94a67881c4a4326f5d8
V2=training-runs/sign-recognizer-v2; V2SHA=8989a03b8af3137659f375f1f7c64507a7341061e77b19a5f677cfa230661497
V2CK=$V2/checkpoints/step-00027000.pt; V2CKSHA=a126bf42c0fa4ce8a00e168efbe785668a9ee98600d1146e0d0503c087ba82fb
for p in "$R10 $R10SHA" "$D20 $D20SHA" "$IDX $IDXSHA" "$STORED $STOREDSHA" "$BT/best.json $BTSHA" "$BTCK $BTCKSHA" \
         "$V2/best.json $V2SHA" "$V2CK $V2CKSHA"; do
  set -- $p; pin "$1" "$2"
done
CLIPS=500
if [ "${SMOKE:-0}" = 1 ]; then OUT=$OUT/smoke/$(date -u +%Y%m%dT%H%M%SZ); CLIPS=5; fi
# a10's list (runpod/fleet/round20_phase_a.sh, phase a10, ARM=gains) without its margin; each arm gives its own
BASE="--mix-key $R10 --mix-sha256 $R10SHA --sentences-key $D20 --sentences-sha256 $D20SHA --clips $CLIPS \
  --selection stage1 --timing sign-fitted --expect-model-sha256 $MODEL --likelihood --device $DEV \
  --variants core_crossfade --word-cache-key $IDX --word-cache-sha256 $IDXSHA --word-cache-n 16 \
  --recognizer-run sign-recognizer-v2 --predicted-duration --expect-duration-model=-0.083,0.3691,18289"

CHECK=$OUT/w5-official-r10-reproduces.json
OFFICIAL_OK=0         # set once the official arm's reproduction check passed (in this run, or stored by an earlier one)
arm() {   # arm NAME OPTIONS...: one write-once run and its report-only merge; the official arm first
  local name=$1; shift
  local part=$OUT/w5-$name-r10-shard0.json merged=$OUT/w5-$name-r10.json
  if [ "$name" != official ]; then
    [ "$OFFICIAL_OK" = 1 ] || die "w5 $name: the official arm's check is not stored"
  fi
  if exists $merged; then
    if [ "$name" = official ]; then exists $CHECK || die "w5 $name: the official arm's check is not stored"; OFFICIAL_OK=1; fi
    echo "stored: $merged (not rerun)"; return 0
  fi
  exists $part || python scripts/round15_compose_eval.py run $BASE "$@" --output-key $part || die "run $name"
  if [ "$name" = official ]; then
    local check=$CHECK
    if ! exists $check; then
      python scripts/round20_compare.py same-codes --whole-read --a $part --b $STORED --form core_crossfade \
        --first $CLIPS --output-key $check
      case $? in
        0) ;;
        3) echo "ALERT w5: official main-form hypotheses differ from the stored a10 with equal motion; going on (counts in $check)" ;;
        *) die "w5: the official arm does not reproduce the stored a10 read; nothing else runs" ;;
      esac
    fi
    OFFICIAL_OK=1
  fi
  python scripts/round15_compose_eval.py merge --report-only --shard-keys $part --output-key $merged || die "merge $name"
  local hash; hash=$(sha $merged); [ -n "$hash" ] || die "w5: no hash of $merged"
  echo "W5 $name $merged $hash"
}

arm official --core-margin 0.1
arm v1 --core-margin 0
arm v2 --core-margin 0 --core-squeeze-cap 1.5
arm v3 --core-margin 0 --core-squeeze-cap 1.25
if [ "${SMOKE:-0}" != 1 ]; then
  V=$OUT/w5-verdict.json
  if exists $V; then echo "stored: $V"
  else
    python scripts/w5_variant_verdict.py --official $OUT/w5-official-r10.json --v1 $OUT/w5-v1-r10.json \
      --v2 $OUT/w5-v2-r10.json --v3 $OUT/w5-v3-r10.json --declared "$W5_DECLARED" --output-key $V || die "verdict"
    echo "W5 verdict $V $(sha $V)"
  fi
fi
done_line 0
