#!/bin/bash
# wrist_freeze.sh — the left-margin freeze read (scripts/wrist_freeze_read.py; rule reports/wrist_freeze_rule.md): FL0.1 against RC0 v5
# (R+P+L). Two stages, declared together in one commit, run from a bundle frozen at the declaring commit (launch with BUNDLE=, never
# POD=; GPU_STRICT=1). Eval only: nothing trains.
#
#   WF_STAGE=A|B WF_PHASE=draws WF_POD=<0-4> SMOKE=1 bash runpod/fleet/wrist_freeze.sh             the smoke only (no fresh sentence)
#   WF_STAGE=A WF_PHASE=draws WF_POD=<0-4> WF_DECLARED=<sha256> bash ...                           stage A: smoke, then this pod's draws
#   WF_STAGE=A WF_PHASE=verdict WF_DECLARED=<sha256> bash ...                                      stage A's go / no-go (CPU)
#   WF_STAGE=B WF_PHASE=draws WF_POD=<0-4> WF_DECLARED=<sha256> bash ...                           stage B (refused until stage A says go):
#                                                                                                  smoke, the draws decision (once, from the
#                                                                                                  smoke alone), then this pod's draws
#   WF_STAGE=B WF_PHASE=reference WF_DECLARED=<sha256> bash ...                                    the baseline's one-time real and blank
#   WF_STAGE=B WF_PHASE=verdict WF_DECLARED=<sha256> bash ...                                      stage B's verdict (CPU), verdict.json last
#   RERUN_CAUSE / ABANDONED_RUNS / RECOVER_DRAWS                                                     as the fresh baseline's job
#
# Pods: five L40S at most ($5.45/h, total at most $6/h); the reference on a pod freed by the draws. BUDGET_SECONDS (default 30 h) is checked
# before every draw. Logs carry counts and exit codes only; every result is write-once; start markers are once-only. Ends with
# WRIST-FREEZE-DONE <status> (0 done, 1 failed, 2 the smoke stopped the job, 3 void: do not retry, 4 stage A said no-go or is not stored).
[ -f "${R2ENV:-/root/r2env.sh}" ] && source "${R2ENV:-/root/r2env.sh}"
export PATH=${VENV_BIN:-/root/venv/bin}:$PATH
THREADS=${THREADS:-8}
export OMP_NUM_THREADS=$THREADS MKL_NUM_THREADS=$THREADS
cd "${ST_REPO:-/root/work/Sign-Translator}" || { echo "WRIST-FREEZE-DONE 1"; exit 1; }
set -uo pipefail
O=acquisition/2026-10-17-v1/youtube-asl-v1
STAGE=${WF_STAGE:-none}
case "$STAGE" in A) D=$O/round20/wrist-freeze-read/stage-a; SMOKE_DRAW=221 ;; B) D=$O/round20/wrist-freeze-read/stage-b; SMOKE_DRAW=201 ;;
  *) echo "ALERT WF_STAGE must be A or B"; echo "WRIST-FREEZE-DONE 1"; exit 1 ;; esac
TS=$(date -u +%Y%m%dT%H%M%SZ)
PHASE=${WF_PHASE:-none}
POD=${WF_POD:-}
RUN=${TS}p${POD:-x}
W=${WORK:-/root/wrist-freeze-$STAGE}
DEV=${DEVICE:-cuda}
T="scripts/wrist_freeze_read.py --stage $STAGE"
WC=scripts/round20_word_cache.py
EXPECT_GPU=${EXPECT_GPU:-NVIDIA L40S}
BUDGET_SECONDS=${BUDGET_SECONDS:-108000}
STEP_TIMEOUT=${STEP_TIMEOUT:-1800}
CHECK_TIMEOUT=${CHECK_TIMEOUT:-3600}
CACHE_TIMEOUT=${CACHE_TIMEOUT:-10800}
RUN_TIMEOUT=${RUN_TIMEOUT:-21600}
REFERENCE_TIMEOUT=${REFERENCE_TIMEOUT:-21600}
CONTROL_TIMEOUT=${CONTROL_TIMEOUT:-900}
UPLOAD_TIMEOUT=${UPLOAD_TIMEOUT:-1200}
VERDICT_TIMEOUT=${VERDICT_TIMEOUT:-14400}
MIN_FREE_GB=${MIN_FREE_GB:-30}
LOG=$W/wrist_freeze.log
STARTED=$(date +%s)
LOGKEY=smoke-$RUN            # cache-$RUN for a cache-only run, $RUN once a declared read's preflight passes, reference-$TS for the reference
OUT=$W/out/$RUN
R10=$O/round10-mixed-v1/manifest.json; R10SHA=ccfd10b8961e95523ac7938c84261c89f22c8ae786af961908fbeba21fa5647a
R14BSHA=710a3941dce4abf099a336705203a719f441c8cac5847b0e59ed7679d515eb7d
W14B=training-runs/tokens-rvq-d0b-prior-r14b-w14b/checkpoints/step-00030000.pt
# the official word-cache recipe (the stacked read's caches): every extra cache
RECIPE="--mix-key $R10 --mix-sha256 $R10SHA --checkpoint-key $W14B --generator-mix-sha256 $R14BSHA --recognizer-run sign-recognizer-v3d \
  --device $DEV --comp-a-job-file runpod/fleet/wrist_freeze.sh"

step() {
  "$@" 2>&1 | tee -a "$LOG"
  local codes=("${PIPESTATUS[@]}")
  [ "${codes[0]}" = 0 ] || return "${codes[0]}"
  [ "${codes[1]}" = 0 ] || { echo "ALERT the log could not be written (tee ${codes[1]})"; return 1; }
  return 0
}
alert() { step echo "ALERT $*" || true; }
run() { step timeout -k 60 "$STEP_TIMEOUT" python $T "$@"; }
run_in() { local limit=$1; shift; step timeout -k 60 "$limit" python $T "$@"; }
# quiet NAME LIMIT CMD...: a step whose output carries figures: to the pod's disk only; the log gets its exit status
quiet() {
  local name=$1 limit=$2; shift 2
  timeout -k 60 "$limit" "$@" > "$W/quiet/$name.log" 2>&1
  local code=$?
  step echo "$name: exit $code" || true
  return "$code"
}
sha_of() { sha256sum "$1" | cut -d' ' -f1; }
stored() { timeout -k 60 "$STEP_TIMEOUT" python $T exists --key "$1"; }
index_sha() { timeout -k 60 "$STEP_TIMEOUT" python $T index-sha --key "$1/index.json"; }

# within LIMIT: LIMIT, or the seconds left of the pod's budget if fewer (at least 1): a step never runs past BUDGET_SECONDS
within() {
  local rem=$(( BUDGET_SECONDS - ($(date +%s) - STARTED) ))
  [ "$rem" -gt 0 ] || rem=1
  if [ "$rem" -lt "$1" ]; then echo "$rem"; else echo "$1"; fi
}

guard() {
  local spent=$(( $(date +%s) - STARTED ))
  [ "$spent" -lt "$BUDGET_SECONDS" ] || { alert "the budget of $BUDGET_SECONDS s is spent ($spent s)"; return 1; }
  local free_gb
  free_gb=$(df -Pk "$W" | awk 'NR==2 {print int($4 / 1048576)}')
  [ "${free_gb:-0}" -ge "$MIN_FREE_GB" ] || { alert "$free_gb GB free on $W, under $MIN_FREE_GB"; return 1; }
  return 0
}

finish() {
  local status=$?
  trap - EXIT
  if [ "$status" != 0 ] && [ -d "$OUT" ] && [ "$PHASE" = draws ]; then
    timeout -k 60 "$UPLOAD_TIMEOUT" python $T upload --partial --out-dir "$OUT" --prefix "$D/partial/$RUN" || alert "partial upload failed"
  fi
  timeout -k 60 "$UPLOAD_TIMEOUT" python $T upload-log --file "$LOG" --key "$D/logs/$LOGKEY.log" || echo "ALERT log upload failed"
  echo "WRIST-FREEZE-DONE $status"
  exit "$status"
}
trap finish EXIT
trap 'exit 143' TERM INT HUP
done_() { exit "$1"; }

case $PHASE in
  draws) case "$POD" in 0|1|2|3|4) ;; *) echo "ALERT WF_POD must be 0 to 4"; done_ 1 ;; esac ;;
  reference) [ "$STAGE" = B ] || { echo "ALERT the reference is stage B's"; done_ 1; }
             [ -z "$POD" ] || { echo "ALERT the reference is one read of every sentence: no WF_POD"; done_ 1; } ;;
  verdict) [ -z "$POD" ] || { echo "ALERT the verdict reads every pod's draws: no WF_POD"; done_ 1; }
           [ "${SMOKE:-0}" = 0 ] || { echo "ALERT a smoke has no verdict"; done_ 1; } ;;
  *) echo "ALERT WF_PHASE must be draws, reference or verdict"; done_ 1 ;;
esac
mkdir -p "$W/quiet" "$W/done" "$OUT" || done_ 1

if [ "$PHASE" = verdict ]; then
  [ -n "${WF_DECLARED:-}" ] || { alert "WF_DECLARED is not set"; done_ 1; }
  LOGKEY=verdict-$TS
  run_in "$VERDICT_TIMEOUT" verdict --declared-sha "$WF_DECLARED" --output-file "$W/verdict/verdict.json"
  status=$?
  [ "$status" = 0 ] || [ "$status" = 2 ] || { alert "the verdict failed"; done_ 1; }
  run_in "$UPLOAD_TIMEOUT" upload --out-dir "$W/verdict" --prefix "$D" || { alert "verdict upload failed"; done_ 1; }
  [ "$status" = 2 ] && { alert "the verdict is void"; done_ 3; }
  done_ 0
fi

# stage B opens nothing of the fresh sets before stage A's stored verdict says go (under the declared rule when one is given)
if [ "$STAGE" = B ] && [ "${SMOKE:-0}" != 1 ]; then
  [ -n "${WF_DECLARED:-}" ] || { alert "WF_DECLARED is not set"; done_ 1; }
  run stage-a-go --declared-sha "$WF_DECLARED" || { alert "stage A's stored verdict does not say go: stage B does not run"; done_ 4; }
fi

guard || done_ 1
timeout -k 60 "$STEP_TIMEOUT" uv pip install -q 'transformers==4.57.6' sentencepiece || { alert "transformers install failed"; done_ 1; }   # W5's version
run inputs --expect-gpu "${EXPECT_GPU// /_}" --set-file "$W/set.json" || { alert "the GPU, stage A's go (stage B), RC0 v5's switch, the sets, the real states or the caches do not hold"; done_ 1; }

# ---- the reference: real and blank, once ---------------------------------------------------------------------------------------
if [ "$PHASE" = reference ]; then
  run_in "$CHECK_TIMEOUT" smoke-check --output-file "$W/smoke-check-$TS.json" --device "$DEV" \
    || { alert "this pod does not reproduce a10's stored composition or environment: it reads nothing"; done_ 2; }
  run_in "$CHECK_TIMEOUT" run-reference --smoke --output-dir "$W/smoke-reference-$TS" --device "$DEV" || { alert "the reference smoke failed"; done_ 2; }
  run_in "$UPLOAD_TIMEOUT" upload --out-dir "$W/smoke-reference-$TS" --prefix "$D/smoke/reference-$TS" || { alert "smoke upload failed"; done_ 2; }
  if [ "${SMOKE:-0}" = 1 ]; then
    step echo "SMOKE done"
    done_ 0
  fi
  [ -n "${WF_DECLARED:-}" ] || { alert "WF_DECLARED is not set: no declared read without the declared rule's SHA-256"; done_ 1; }
  LOGKEY=reference-$TS
  cause=()
  [ -n "${RERUN_CAUSE:-}" ] && cause=(--rerun-cause "$RERUN_CAUSE")
  run reference-start --run "$TS" ${cause[@]+"${cause[@]}"} || { alert "the reference start refused (it stands, or an earlier start needs RERUN_CAUSE)"; done_ 1; }
  guard || done_ 1
  run_in "$(within "$REFERENCE_TIMEOUT")" run-reference --declared-sha "$WF_DECLARED" --output-dir "$W/reference" --device "$DEV"
  code=$?
  [ "$code" = 0 ] || [ "$code" = 3 ] || { alert "the reference read failed"; done_ 1; }
  run_in "$UPLOAD_TIMEOUT" upload --out-dir "$W/reference" --prefix "$D/reference" || { alert "reference upload failed"; done_ 1; }
  [ "$code" = 3 ] && { alert "the reference control did not hold: the report will be void; not retried"; done_ 3; }
  done_ 0
fi

# cache K PREFIX ENTRIES SAMPLES CHOOSE: draw K's best-of-N cache of the listed (extra) entries, 4 shard processes, write-once and resumable per shard
cache() {
  local k=$1 prefix=$2 entries=$3 samples=$4 choose=$5 pids=() failed=0 q running ended=" " esha
  esha=$(sha_of "$entries")
  if stored "$prefix/index.json"; then step echo "draw $k: extra cache stored"; return 0; fi
  for s in 0 1 2 3; do
    # a shard stored by an earlier run is kept (round20_word_cache.py refuses to write it again): a rerun builds only the missing shards
    if stored "$prefix/shard-$s-of-4.json"; then step echo "draw $k: cache shard $s stored"; continue; fi
    OMP_NUM_THREADS=$(( THREADS / 4 > 0 ? THREADS / 4 : 1 )) timeout -k 60 "$(within "$CACHE_TIMEOUT")" python $WC run --prefix "$prefix" $RECIPE \
      --entries-file "$entries" --entries-sha256 "$esha" --samples "$samples" --choose "$choose" --shards 4 --shard $s --draw "$k" \
      > "$W/quiet/cache-$k-$s.log" 2>&1 & pids+=($!)
  done
  while :; do       # a failed shard does not stop its siblings: each finishes and stores its shard (a killed shard would leave sample files
                    # without its shard file, and a rerun samples other bits: refused). The rerun builds only the shards still missing.
    running=0
    for q in "${pids[@]:-}"; do
      [ -n "$q" ] || continue
      case "$ended" in *" $q "*) continue ;; esac
      if kill -0 "$q" 2>/dev/null; then running=1; continue; fi
      wait "$q" || failed=1; ended="$ended$q "
    done
    [ $running = 0 ] && break
    sleep 10
  done
  wait
  step echo "draw $k: cache shards exit $failed" || true
  [ $failed = 0 ] || { alert "draw $k: a cache shard failed (logs on the pod); stored shards are kept"; return 1; }
  quiet "cache-merge-$k" "$STEP_TIMEOUT" python $WC merge --prefix "$prefix" --shards 4 || { alert "draw $k: cache merge failed"; return 1; }
  return 0
}

# read_draw K DIR PLAN ENTRIES EXTRAPREFIX [--smoke] [--void-prefix V]: run, control (status 3: void)
read_draw() {
  local k=$1 dir=$2 plan=$3 entries=$4 xprefix=$5; shift 5
  local xsha
  guard || return 1
  mkdir -p "$dir" || return 1
  xsha=$(index_sha "$xprefix") || { alert "draw $k: no extra cache index"; return 1; }
  local smoke=(); [ "${1:-}" = --smoke ] && { smoke=(--smoke); shift; }
  quiet "run-draw$k-$RUN" "$(within "$RUN_TIMEOUT")" python $T run-draw --draw "$k" --plan "$plan" --entries "$entries" --extra-cache-key "$xprefix/index.json" \
    --extra-cache-sha256 "$xsha" --output-dir "$dir" --device "$DEV" ${smoke[@]+"${smoke[@]}"} || { alert "draw $k: the run failed"; return 1; }
  run_in "$CONTROL_TIMEOUT" control --draw "$k" --plan "$plan" --entries "$entries" --dir "$dir" --output-file "$dir/control.json" \
    ${smoke[@]+"${smoke[@]}"} "$@"
  local control=$?
  [ "$control" != 3 ] || { alert "draw $k: its control did not hold: void, do not retry"; return 3; }
  [ "$control" = 0 ] || { alert "draw $k: the control did not run"; return 1; }
  return 0
}

# ---- smoke: a10's stored D20 read reproduced by this engine, then every form on up to 6 How2Sign c02 train sentences (the first 5 L
# changes), on the stage's first draw's stacked and timed caches plus a 4-sample extra cache of the entries both lack (no fresh sentence) --
SMOKE_OUT=$W/out/smoke-$RUN
mkdir -p "$SMOKE_OUT" || done_ 2
run_in "$CHECK_TIMEOUT" smoke-check --output-file "$SMOKE_OUT/smoke-check.json" --device "$DEV"
code=$?
[ "$code" = 0 ] || { alert "this pod does not reproduce a10's stored composition or environment: it runs nothing else"; done_ 2; }
run entries --smoke --output-file "$SMOKE_OUT/entries.json" --extra-file "$SMOKE_OUT/extra.json" || { alert "smoke entries failed"; done_ 2; }
run plan --smoke --output-file "$SMOKE_OUT/plan.json" || { alert "smoke plan failed (the stored caches of draw 201 pinned and complete?)"; done_ 2; }
cache $SMOKE_DRAW "$D/smoke/cache-$RUN" "$SMOKE_OUT/extra.json" 4 4 || { alert "smoke cache failed"; done_ 2; }
SMOKE_T0=$(date +%s)
read_draw $SMOKE_DRAW "$SMOKE_OUT/draw$SMOKE_DRAW" "$SMOKE_OUT/plan.json" "$SMOKE_OUT/entries.json" "$D/smoke/cache-$RUN" --smoke || { alert "smoke failed"; done_ 2; }
SMOKE_SECONDS=$(( $(date +%s) - SMOKE_T0 ))
run_in "$UPLOAD_TIMEOUT" upload --out-dir "$SMOKE_OUT" --prefix "$D/smoke/$RUN" || { alert "smoke upload failed"; done_ 2; }
if [ "${SMOKE:-0}" = 1 ]; then
  step echo "SMOKE done"
  done_ 0
fi
if [ "$STAGE" = B ]; then      # the 15-draw fallback, decided once (write-once), by pod 0 from its own smoke's rate alone, before any draw
  if [ "$POD" = 0 ]; then
    run draws-decision --smoke-shard "$SMOKE_OUT/draw$SMOKE_DRAW/run-draw$SMOKE_DRAW.json" --seconds "$SMOKE_SECONDS" \
      || { alert "the draws decision failed"; done_ 1; }
  else                         # every other pod waits for pod 0's stored decision (its pods and draws depend on it)
    waited=0
    until stored "$D/inputs/draws.json"; do
      [ "$waited" -lt "${DECISION_WAIT:-7200}" ] || { alert "no draws decision from pod 0 after $waited s"; done_ 1; }
      sleep 60; waited=$(( waited + 60 ))
    done
  fi
fi

# ---- the declared read -----------------------------------------------------------------------------------------------------------
[ -n "${WF_DECLARED:-}" ] || { alert "WF_DECLARED is not set: no declared read without the declared rule's SHA-256"; done_ 1; }
E=$W/inputs-$RUN
mkdir -p "$E" || done_ 1
run entries --output-file "$E/entries.json" --extra-file "$E/extra.json" --store-key "$D/inputs/entries.json" --extra-key "$D/inputs/extra.json" \
  || { alert "entries refused (timing, the stored entry lists, or other stored entries)"; done_ 1; }
abandoned=()
[ -n "${ABANDONED_RUNS:-}" ] && read -r -a abandoned <<< "$ABANDONED_RUNS" && abandoned=(--abandoned-run "${abandoned[@]}")
cause=()
[ -n "${RERUN_CAUSE:-}" ] && cause=(--rerun-cause "$RERUN_CAUSE")
recover=()
[ -n "${RECOVER_DRAWS:-}" ] && read -r -a recover <<< "$RECOVER_DRAWS" && recover=(--recover "${recover[@]}")
run preflight --declared-sha "$WF_DECLARED" --prefix "$D" --pod "$POD" --out-dir "$OUT" --todo-file "$W/todo.txt" ${cause[@]+"${cause[@]}"} \
  ${abandoned[@]+"${abandoned[@]}"} ${recover[@]+"${recover[@]}"} || { alert "preflight refused"; done_ 1; }
TODO=$(cat "$W/todo.txt")
if [ "${WF_CACHE_ONLY:-0}" = 1 ]; then          # extra caches only: no instrument reads a fresh sentence; logged apart from declared reads
  LOGKEY=cache-$RUN
  for k in $TODO; do
    guard || done_ 1
    XP=$(timeout -k 60 "$STEP_TIMEOUT" python $T extra-prefix --draw "$k") || { alert "draw $k: no usable extra-cache folder"; done_ 1; }
    cache "$k" "$XP" "$E/extra.json" 16 4,8,16 || done_ 1
  done
  step echo "pod $POD: extra caches of $(echo $TODO | wc -w) draws stored"
  done_ 0
fi
run plan --output-file "$E/plan.json" --store-key "$D/inputs/plan.json" || { alert "plan refused: a stored cache is not the pinned one or complete, or another plan stands"; done_ 1; }
LOGKEY=$RUN
for src in ${RECOVER_DRAWS:-}; do
  k=${src##*/draw}
  run_in "$UPLOAD_TIMEOUT" recover-draw --declared-sha "$WF_DECLARED" --preflight-file "$OUT/preflight.json" --prefix "$D" --from "$src" \
    --draw "$k" --plan "$E/plan.json" --entries "$E/entries.json" --out-dir "$W/recover" --void-prefix "$D/void"
  code=$?
  [ "$code" = 3 ] && { alert "draw $k: its control did not hold: the read is void; not retried"; done_ 3; }
  [ "$code" = 0 ] || { alert "recovery of $src ended $code"; done_ "$code"; }
done
if [ -n "$TODO" ]; then
  run start --prefix "$D" --run "$RUN" --out-dir "$OUT" || { alert "the start marker refused"; done_ 1; }
fi
cp "$E/plan.json" "$OUT/plan.json" || done_ 1
for k in $TODO; do
  run others --prefix "$D" --run "$RUN" || { alert "the read is void: this pod stops"; done_ 1; }
  guard || done_ 1
  # the draw's extra-cache folder: caches/draw<K>/, or the declared retry folder caches/draw<K>-r<n>/ when an earlier build left sample
  # files no stored shard names (timed_vocab_read.extra_folder on this read's prefix); the control accepts only the lowest-n complete index
  XP=$(timeout -k 60 "$STEP_TIMEOUT" python $T extra-prefix --draw "$k") || { alert "draw $k: no usable extra-cache folder"; done_ 1; }
  cache "$k" "$XP" "$E/extra.json" 16 4,8,16 || done_ 1
  read_draw "$k" "$OUT/draw$k" "$OUT/plan.json" "$E/entries.json" "$XP" --void-prefix "$D/void"
  status=$?
  if [ "$status" = 3 ]; then                     # the failed draw is promoted (control.json reproduced=false): the report is written void
    run_in "$UPLOAD_TIMEOUT" upload --out-dir "$OUT/draw$k" --prefix "$D/draws/draw$k" || alert "draw $k: the void draw's upload failed"
    mv "$OUT/draw$k" "$W/done/draw$k-$RUN-void" || true
    done_ 3
  fi
  [ "$status" = 0 ] || done_ "$status"          # the exit trap uploads this run's unfinished work to $D/partial/$RUN only
  run_in "$UPLOAD_TIMEOUT" upload --out-dir "$OUT/draw$k" --prefix "$D/draws/draw$k" || { alert "draw $k: upload failed"; done_ 1; }
  mv "$OUT/draw$k" "$W/done/draw$k-$RUN" || done_ 1
  step echo "draw $k final; spent $(( $(date +%s) - STARTED )) s of $BUDGET_SECONDS"
done
step echo "pod $POD: $(echo $TODO | wc -w) draws read"
done_ 0
