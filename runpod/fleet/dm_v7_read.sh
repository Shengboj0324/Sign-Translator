#!/bin/bash
# dm_v7_read.sh — the candidate v7 read (scripts/dm_v7_read.py; rule reports/dm_v7_read_rule.md): v6 + the news bank fill against v6.
# Two stages, declared together, run from a bundle frozen at the declaring commit (launch with BUNDLE=, never POD=; GPU_STRICT=1).
# Eval only: nothing trains. The base (v6) is the left-margin freeze read's stored readings; this job reads v7 on changed sentences.
#
#   DM_STAGE=A DM_PHASE=measure bash runpod/fleet/dm_v7_read.sh                     the GPU dry run before declaration: dev draw 221
#                                                                                    only, measures the reproduction (no declared rule)
#   DM_STAGE=A|B DM_PHASE=plan DM_DECLARED=<sha256> bash ...                         the stage's plan (CPU), stored write-once
#   DM_STAGE=A|B DM_PHASE=preflight DM_POD=<0-2> DM_DECLARED=<sha256> bash ...       the pod's preflight only (pins, plan, environment)
#   DM_STAGE=A|B DM_PHASE=draws DM_POD=<0-2> DM_DECLARED=<sha256> bash ...           preflight, then this pod's draws (stage B: refused until
#                                                                                    stage A says go)
#   DM_STAGE=A|B DM_PHASE=verdict DM_DECLARED=<sha256> bash ...                      the stage's verdict (CPU), verdict.json last
#
# Logs carry counts and exit codes only; every result is write-once. Ends with DM-V7-DONE <status> (0 done, 1 failed, 3 void: a control
# miss after v7's readings, do not retry, 4 stage A said no-go or is not stored, 5 refused on this pod: a preflight, reproduction or
# environment miss before any v7 reading, recorded under refused/; run the pod's draws on another pod).
[ -f "${R2ENV:-/root/r2env.sh}" ] && source "${R2ENV:-/root/r2env.sh}"
export PATH=${VENV_BIN:-/root/venv/bin}:$PATH
THREADS=${THREADS:-8}
export OMP_NUM_THREADS=$THREADS MKL_NUM_THREADS=$THREADS
cd "${ST_REPO:-/root/work/Sign-Translator}" || { echo "DM-V7-DONE 1"; exit 1; }
set -uo pipefail
O=acquisition/2026-10-17-v1/youtube-asl-v1/round20/dm-v7-read
STAGE=${DM_STAGE:-none}
case "$STAGE" in A) D=$O/stage-a; DRAWS="221 222 223 224 225 226 227 228"; PODS=2 ;;
  B) D=$O/stage-b; DRAWS="201 202 203 204 205 206 207 208 209 210 211 212 213 214 215"; PODS=3 ;;
  *) echo "ALERT DM_STAGE must be A or B"; echo "DM-V7-DONE 1"; exit 1 ;; esac
PHASE=${DM_PHASE:-none}
POD=${DM_POD:-}
TS=$(date -u +%Y%m%dT%H%M%SZ)
W=${WORK:-/root/dm-v7-$STAGE}
DEV=${DEVICE:-cuda}
T="scripts/dm_v7_read.py --stage $STAGE"
STEP_TIMEOUT=${STEP_TIMEOUT:-3600}
RUN_TIMEOUT=${RUN_TIMEOUT:-14400}
LOG=$W/dm_v7.log
mkdir -p "$W/out" || { echo "DM-V7-DONE 1"; exit 1; }

step() { "$@" 2>&1 | tee -a "$LOG"; local c=("${PIPESTATUS[@]}"); [ "${c[0]}" = 0 ] || return "${c[0]}"; return 0; }
alert() { step echo "ALERT $*" || true; }
finish() {
  local status=$?
  trap - EXIT
  timeout -k 60 600 python $T put --file "$LOG" --key "$D/logs/$PHASE-${POD:-x}-$TS.log" || echo "ALERT log upload failed"
  echo "DM-V7-DONE $status"
  exit "$status"
}
trap finish EXIT
trap 'exit 143' TERM INT HUP

timeout -k 60 "$STEP_TIMEOUT" uv pip install -q 'transformers==4.57.6' sentencepiece || { alert "transformers install failed"; exit 1; }

if [ "$PHASE" = measure ]; then
  [ "$STAGE" = A ] || { alert "the measurement is stage A's (dev draw 221)"; exit 1; }
  step timeout -k 60 "$RUN_TIMEOUT" python $T repro-measure --draw 221 --output-file "$W/out/repro-measure-$TS.json" --device "$DEV" \
    || { alert "the measurement failed"; exit 1; }
  step python $T put --file "$W/out/repro-measure-$TS.json" --key "$D/dry-run/repro-measure-$TS.json" \
    || { alert "upload failed"; exit 1; }
  exit 0
fi
[ -n "${DM_DECLARED:-}" ] || { alert "DM_DECLARED is not set: no declared read without the declared rule's SHA-256"; exit 1; }
if [ "$STAGE" = B ]; then
  step timeout -k 60 "$STEP_TIMEOUT" python $T stage-a-go --declared-sha "$DM_DECLARED" || { alert "stage A does not say go"; exit 4; }
fi
case $PHASE in
  plan)
    step timeout -k 60 "$RUN_TIMEOUT" python $T plan --declared-sha "$DM_DECLARED" --output-file "$W/out/plan.json" --store-key "$D/inputs/plan.json" \
      || { alert "a precondition refused the plan (nothing read)"; exit 1; }
    exit 0 ;;
  preflight|draws)
    case "$POD" in 0|1|2) ;; *) alert "DM_POD must be 0 to $((PODS - 1))"; exit 1 ;; esac
    step timeout -k 60 "$STEP_TIMEOUT" python $T fetch --key "$D/inputs/plan.json" --output-file "$W/plan.json" || { alert "no stored plan"; exit 1; }
    MINE=""; i=0
    for k in $DRAWS; do [ $(( i % PODS )) = "$POD" ] && MINE="$MINE $k"; i=$((i + 1)); done
    step timeout -k 60 "$STEP_TIMEOUT" python $T preflight --declared-sha "$DM_DECLARED" --plan "$W/plan.json" --draws $MINE
    pre=$?
    if [ "$pre" != 0 ]; then
      step python $T put --file "$LOG" --key "$D/refused/preflight-p$POD-$TS.log" || true
      alert "preflight refused this pod (status $pre): run its draws on another pod"; exit 5
    fi
    [ "$PHASE" = preflight ] && exit 0
    for k in $MINE; do
      dir=$W/out/draw$k
      step timeout -k 60 "$RUN_TIMEOUT" python $T run-draw --declared-sha "$DM_DECLARED" --draw "$k" --plan "$W/plan.json" --output-dir "$dir" --device "$DEV"
      code=$?
      if [ "$code" = 5 ]; then
        step python $T put-dir --dir "$dir" --prefix "$D/refused/draw$k-$TS" || alert "draw $k: the refusal record did not upload"
        alert "draw $k: the reproduction or environment check refused this pod; no v7 reading taken; run it on another pod"; exit 5
      fi
      [ "$code" = 0 ] || { alert "draw $k failed"; exit 1; }
      step python $T control --draw "$k" --plan "$W/plan.json" --dir "$dir" --output-file "$dir/control.json"
      control=$?
      step python $T put-dir --dir "$dir" --prefix "$D/draws/draw$k" || { alert "draw $k: upload failed"; exit 1; }
      [ "$control" = 3 ] && { alert "draw $k: the control did not hold after v7's readings: void, not retried"; exit 3; }
      [ "$control" = 0 ] || { alert "draw $k: the control did not run"; exit 1; }
    done
    exit 0 ;;
  verdict)
    step timeout -k 60 "$RUN_TIMEOUT" python $T verdict --declared-sha "$DM_DECLARED" --output-file "$W/out/verdict.json"
    code=$?
    [ "$code" = 0 ] || [ "$code" = 2 ] || { alert "the verdict failed"; exit 1; }
    step python $T put --file "$W/out/verdict.json" --key "$D/verdict.json" || { alert "verdict upload failed"; exit 1; }
    [ "$code" = 2 ] && exit 3
    exit 0 ;;
  *) alert "DM_PHASE must be measure, plan, preflight, draws or verdict"; exit 1 ;;
esac
