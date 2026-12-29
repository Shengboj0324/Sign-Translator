#!/bin/bash
# fresh_baseline.sh — the fresh baseline read (scripts/fresh_baseline_read.py; rule reports/fresh_baseline_rule.md, a DRAFT until
# declared): REPORT ONLY. RC0 v5 (R+P+L), RC0 v4 (R+P) and RC0 official on dm70-fresh-v1-test (2,000) and the FLEURS stratum (450), each
# composed per draw by the meaning pack read's engine; real signing and the duration-matched blank read once (the reference). Eval only:
# nothing trains; nothing is adopted.
#
#   FB_PHASE=draws FB_POD=<0-4> SMOKE=1 bash runpod/fleet/fresh_baseline.sh                    the smoke only (no fresh sentence)
#   FB_PHASE=draws FB_POD=<0-4> FB_DECLARED=<sha256> FB_CACHE_ONLY=1 bash ...                  the smoke, then this pod's extra caches only
#   FB_PHASE=draws FB_POD=<0-4> FB_DECLARED=<sha256> bash ...                                  the smoke, then this pod's draws
#   FB_PHASE=reference SMOKE=1 bash ...                                                        the reference smoke (How2Sign c02 train only)
#   FB_PHASE=reference FB_DECLARED=<sha256> bash ...                                           the smoke, then real and blank on every sentence
#   FB_PHASE=verdict FB_DECLARED=<sha256> bash ...                                             last: the report (CPU), verdict.json last
#   RERUN_CAUSE / ABANDONED_RUNS / RECOVER_DRAWS                                                 as the L-confirm read's job
#
# Pods: five L40S at most, $5.45/h with no other project pod running (total at most $6/h); the reference runs on a pod freed by the
# draws (never a sixth GPU pod). Cost and wall time: the rule's section 9. BUDGET_SECONDS (default 30 h) is checked before every draw.
# Every other convention (resume, write-once, void markers, partial uploads, start markers, counts-only logs) is the L-confirm job's.
# Ends with FRESH-BASELINE-DONE <status> (0 done, 1 failed, 2 the smoke stopped the job, 3 void: do not retry).
[ -f "${R2ENV:-/root/r2env.sh}" ] && source "${R2ENV:-/root/r2env.sh}"
export PATH=${VENV_BIN:-/root/venv/bin}:$PATH
THREADS=${THREADS:-8}
export OMP_NUM_THREADS=$THREADS MKL_NUM_THREADS=$THREADS
cd "${ST_REPO:-/root/work/Sign-Translator}" || { echo "FRESH-BASELINE-DONE 1"; exit 1; }
set -uo pipefail
O=acquisition/2026-10-17-v1/youtube-asl-v1
D=$O/round20/fresh-baseline-read
TS=$(date -u +%Y%m%dT%H%M%SZ)
PHASE=${FB_PHASE:-none}
POD=${FB_POD:-}
RUN=${TS}p${POD:-x}
W=${WORK:-/root/fresh-baseline}
DEV=${DEVICE:-cuda}
T=scripts/fresh_baseline_read.py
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
LOG=$W/fresh_baseline.log
STARTED=$(date +%s)
LOGKEY=smoke-$RUN            # cache-$RUN for a cache-only run, $RUN once a declared read's preflight passes, reference-$TS for the reference
OUT=$W/out/$RUN
R10=$O/round10-mixed-v1/manifest.json; R10SHA=ccfd10b8961e95523ac7938c84261c89f22c8ae786af961908fbeba21fa5647a
R14BSHA=710a3941dce4abf099a336705203a719f441c8cac5847b0e59ed7679d515eb7d
W14B=training-runs/tokens-rvq-d0b-prior-r14b-w14b/checkpoints/step-00030000.pt
# the official word-cache recipe (the stacked read's caches): every extra cache
RECIPE="--mix-key $R10 --mix-sha256 $R10SHA --checkpoint-key $W14B --generator-mix-sha256 $R14BSHA --recognizer-run sign-recognizer-v3d \
  --device $DEV --comp-a-job-file runpod/fleet/fresh_baseline.sh"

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
  echo "FRESH-BASELINE-DONE $status"
  exit "$status"
}
trap finish EXIT
trap 'exit 143' TERM INT HUP
done_() { exit "$1"; }

case $PHASE in
  draws) case "$POD" in 0|1|2|3|4) ;; *) echo "ALERT FB_POD must be 0 to 4"; done_ 1 ;; esac ;;
  reference) [ -z "$POD" ] || { echo "ALERT the reference is one read of every sentence: no FB_POD"; done_ 1; } ;;
  verdict) [ -z "$POD" ] || { echo "ALERT the report reads every pod's draws: no FB_POD"; done_ 1; }
           [ "${SMOKE:-0}" = 0 ] || { echo "ALERT a smoke has no report"; done_ 1; } ;;
  *) echo "ALERT FB_PHASE must be draws, reference or verdict"; done_ 1 ;;
esac
mkdir -p "$W/quiet" "$W/done" "$OUT" || done_ 1

if [ "$PHASE" = verdict ]; then
  [ -n "${FB_DECLARED:-}" ] || { alert "FB_DECLARED is not set"; done_ 1; }
  LOGKEY=verdict-$TS
  run_in "$VERDICT_TIMEOUT" report --declared-sha "$FB_DECLARED" --prefix "$D" --output-file "$W/verdict/verdict.json"
  status=$?
  [ "$status" = 0 ] || [ "$status" = 2 ] || { alert "the report failed"; done_ 1; }
  run_in "$UPLOAD_TIMEOUT" upload --out-dir "$W/verdict" --prefix "$D" || { alert "report upload failed"; done_ 1; }
  [ "$status" = 2 ] && { alert "the report is void"; done_ 3; }
  done_ 0
fi

guard || done_ 1
timeout -k 60 "$STEP_TIMEOUT" uv pip install -q 'transformers==4.57.6' sentencepiece || { alert "transformers install failed"; done_ 1; }   # W5's version
run inputs --expect-gpu "${EXPECT_GPU// /_}" --set-file "$W/set.json" || { alert "the GPU, RC0 v5's switch, the sets, the real states or the caches do not hold"; done_ 1; }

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
  [ -n "${FB_DECLARED:-}" ] || { alert "FB_DECLARED is not set: no declared read without the declared rule's SHA-256"; done_ 1; }
  LOGKEY=reference-$TS
  cause=()
  [ -n "${RERUN_CAUSE:-}" ] && cause=(--rerun-cause "$RERUN_CAUSE")
  run reference-start --run "$TS" ${cause[@]+"${cause[@]}"} || { alert "the reference start refused (it stands, or an earlier start needs RERUN_CAUSE)"; done_ 1; }
  guard || done_ 1
  run_in "$(within "$REFERENCE_TIMEOUT")" run-reference --declared-sha "$FB_DECLARED" --output-dir "$W/reference" --device "$DEV"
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
# changes), on draw 201's stacked and timed caches plus a 4-sample extra cache of the entries both lack -----------------------------
SMOKE_OUT=$W/out/smoke-$RUN
mkdir -p "$SMOKE_OUT" || done_ 2
run_in "$CHECK_TIMEOUT" smoke-check --output-file "$SMOKE_OUT/smoke-check.json" --device "$DEV"
code=$?
[ "$code" = 0 ] || { alert "this pod does not reproduce a10's stored composition or environment: it runs nothing else"; done_ 2; }
run entries --smoke --output-file "$SMOKE_OUT/entries.json" --extra-file "$SMOKE_OUT/extra.json" || { alert "smoke entries failed"; done_ 2; }
run plan --smoke --output-file "$SMOKE_OUT/plan.json" || { alert "smoke plan failed (the stored caches of draw 201 pinned and complete?)"; done_ 2; }
cache 201 "$D/smoke/cache-$RUN" "$SMOKE_OUT/extra.json" 4 4 || { alert "smoke cache failed"; done_ 2; }
read_draw 201 "$SMOKE_OUT/draw201" "$SMOKE_OUT/plan.json" "$SMOKE_OUT/entries.json" "$D/smoke/cache-$RUN" --smoke || { alert "smoke failed"; done_ 2; }
run_in "$UPLOAD_TIMEOUT" upload --out-dir "$SMOKE_OUT" --prefix "$D/smoke/$RUN" || { alert "smoke upload failed"; done_ 2; }
if [ "${SMOKE:-0}" = 1 ]; then
  step echo "SMOKE done"
  done_ 0
fi

# ---- the declared read -----------------------------------------------------------------------------------------------------------
[ -n "${FB_DECLARED:-}" ] || { alert "FB_DECLARED is not set: no declared read without the declared rule's SHA-256"; done_ 1; }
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
run preflight --declared-sha "$FB_DECLARED" --prefix "$D" --pod "$POD" --out-dir "$OUT" --todo-file "$W/todo.txt" ${cause[@]+"${cause[@]}"} \
  ${abandoned[@]+"${abandoned[@]}"} ${recover[@]+"${recover[@]}"} || { alert "preflight refused"; done_ 1; }
TODO=$(cat "$W/todo.txt")
if [ "${FB_CACHE_ONLY:-0}" = 1 ]; then          # extra caches only: no instrument reads a fresh sentence; logged apart from declared reads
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
  run_in "$UPLOAD_TIMEOUT" recover-draw --declared-sha "$FB_DECLARED" --preflight-file "$OUT/preflight.json" --prefix "$D" --from "$src" \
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
