#!/usr/bin/env bash
# clean_prior_s2_read.sh — clean retrain stage 2's read of P0 against W14b (reports/clean_retrain_stage2_rule.md, declared
# 2027-01-02 05:25 UTC; a full run needs the declared rule's SHA-256 in S2_DECLARED, checked against the file).
#   S2_PHASE=entries                          text only, once
#   S2_PHASE=references S2_ARM=C|W            reference clips' copy features (real and the arm's round trip)
#   S2_PHASE=words S2_ARM=C|W S2_SHARD=k S2_SHARDS=n   the W read (16 samples per entry, draws 325-340)
#   S2_PHASE=sentences S2_DRAW=301..324       one draw of S, both arms, the canary first
#   S2_PHASE=verdict                          every condition and the outcome
# C_KEY / C_SHA256: P0's last checkpoint (leg 2, step 21000). SMOKE=N: N items under .../clean-prior-s2/smoke/<stamp>,
# any C (C_MIX_SHA256 its mix). DRY_RUN=1: print the command and exit. S2-READ-DONE at the end.
set -uo pipefail
PHASE=${S2_PHASE:?S2_PHASE}
PREFIX=acquisition/2026-10-17-v1/youtube-asl-v1/round20/clean-prior-s2
ARGS=(python scripts/clean_prior_s2_read.py "$PHASE" --device cuda)
if [ "${SMOKE:-0}" != 0 ]; then
  LOGPREFIX="$PREFIX/smoke/${SMOKE_STAMP:?SMOKE_STAMP}"
  ARGS+=(--smoke "$SMOKE" --prefix "$LOGPREFIX" ${C_MIX_SHA256:+--c-mix-sha256 $C_MIX_SHA256})
else
  LOGPREFIX="$PREFIX"
  ARGS+=(--prefix "$PREFIX")
fi
case "$PHASE" in
  entries|verdict) ;;
  references|words) ARGS+=(--arm "${S2_ARM:?S2_ARM}"); [ "$PHASE" = words ] && ARGS+=(--shard "${S2_SHARD:-0}" --shards "${S2_SHARDS:-1}") ;;
  sentences) ARGS+=(--draw "${S2_DRAW:?S2_DRAW}") ;;
  *) echo "unknown phase $PHASE"; exit 1 ;;
esac
if [ "$PHASE" = sentences ] || [ "${S2_ARM:-}" = C ]; then ARGS+=(--c-key "${C_KEY:?C_KEY}" --c-sha256 "${C_SHA256:?C_SHA256}"); fi
if [ "${DRY_RUN:-0}" = 1 ]; then printf '%s\n' "${ARGS[@]}"; exit 0; fi
cd /root/work/Sign-Translator 2>/dev/null || true
if [ "${SMOKE:-0}" = 0 ]; then
  [ -n "${S2_DECLARED:-}" ] || { echo "no declared rule (S2_DECLARED): a full run is refused"; echo S2-READ-DONE; exit 1; }
  [ "$(sha256sum reports/clean_retrain_stage2_rule.md | cut -d' ' -f1)" = "$S2_DECLARED" ] || { echo "the rule is not the declared one"; echo S2-READ-DONE; exit 1; }
  grep -q '^Declared [0-9-]* [0-9:]* UTC' reports/clean_retrain_stage2_rule.md || { echo "the rule carries no declaration line"; echo S2-READ-DONE; exit 1; }
fi
source /root/r2env.sh
export PATH=/root/venv/bin:$PATH OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8
if [ "$PHASE" = sentences ]; then    # instrument v1 (T5) needs transformers: W5's and the L-confirm read's pinned version
  uv pip install -q 'transformers==4.57.6' sentencepiece || { echo "transformers install failed"; echo S2-READ-DONE; exit 1; }
fi
echo "S2 $PHASE ${S2_ARM:-} ${S2_DRAW:-} $(date -u)"
"${ARGS[@]}" > /root/s2-read.log 2>&1
s=$?; tail -5 /root/s2-read.log
python -c "import os,sys; from signtranslator.data.text_motion_dataset import R2Store; R2Store(os.environ).put(sys.argv[1], open(sys.argv[2],'rb').read())" \
  "$LOGPREFIX/logs/$PHASE-${S2_ARM:-x}-${S2_DRAW:-x}-${S2_SHARD:-0}-$(date -u +%Y%m%dT%H%M%S).log" /root/s2-read.log || true
[ $s = 0 ] || echo "FAILED $PHASE (status $s)"
echo S2-READ-DONE
exit $s
