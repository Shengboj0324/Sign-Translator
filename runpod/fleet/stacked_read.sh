#!/bin/bash
# stacked_read.sh — the stacked candidate read (scripts/stacked_read.py; rule reports/stacked_read_rule.md, a DRAFT until declared): the base form W5's
# verdict adopts plus every lever that passed its own declared read (W2(b)'s finger filter, draw consensus, the gated vocabulary), read by instrument v1
# and recogniser v2 on the 359 fresh FLORES dev sentences no instrument has read, over 32 fresh draws (201-232). Eval only: nothing trains; the only
# generation is the read's own word caches (the official recipe: W14b, gains on, best of 16 by v3d).
#
#   STK_PHASE=draws STK_POD=<0-3> SMOKE=1 bash runpod/fleet/stacked_read.sh                     the smoke only (no fresh sentence, no draw 201-232)
#   STK_PHASE=draws STK_POD=<0-3> STK_DECLARED=<sha256> STK_CACHE_ONLY=1 bash ...             the smoke, then this pod's caches only (no instrument read
#                                                                                              of a fresh sentence; needs gate.json, no lever verdict)
#   STK_PHASE=draws STK_POD=<0-3> STK_DECLARED=<sha256> bash ...                              the smoke, then this pod's draws: cache (if not stored), compose,
#                                                                                              read, control, upload (needs every lever verdict: the plan)
#   STK_PHASE=consensus STK_DECLARED=<sha256> bash ...                                        after all 32 draws: each group's consensus picks (CPU)
#   STK_PHASE=verdict STK_DECLARED=<sha256> bash ...                                          last: the verdict (CPU), verdict.json last
#   RERUN_CAUSE / ABANDONED_RUNS / RECOVER_DRAWS                                              as W2(b)'s job (runpod/fleet/w2b_finger_read.sh)
#
# Pods: four L40S (GPU_STRICT=1 GPU="NVIDIA L40S"; `inputs` refuses any other type). Pod p reads draws 201+p, 205+p, ..., 229+p (eight each). Budget: total
# Runpod spend under $6/h: alongside W2(b)'s two pods ($2.22/h) at most three of these ($3.27/h); four ($4.36/h) once W2(b)'s pods are gone.
# Estimated (not measured on a pod): a draw's cache about 4.5 L40S-hours (about 820 entries x 16 samples, W5's rate), its read about 0.5 h (four forms,
# 359 sentences, v1 and v2); about 4.9-5.5 h per draw, 157-176 GPU-hours for 32 draws plus about 4 for the smokes: about $175-195 at $1.09/h; worst case
# (1.5x) about $290. Wall time about 40-44 h on four pods. BUDGET_SECONDS (default 48 h) is checked before every draw.
# Timeouts: inputs, plan, entries 30 min; smoke check 1 h; each cache shard CACHE_TIMEOUT 6 h; cache merge 30 min; a draw's run RUN_TIMEOUT 2 h; its
# control 15 min; each upload 20 min; consensus 2 h per group; verdict 3 h; each plus a 60 s kill grace.
# Per draw: the run's output (figures) to the pod's disk only; the control (structure only); then the draw's files to $D/draws/draw<K>/ in order (points,
# shard, control.json last), write-once. A control miss writes a void marker and promotes the failed draw (control.json with reproduced=false), so the
# verdict is written void; not retried. Before each draw the pod stops on any void marker. A failure uploads the run's unfinished work to $D/partial/<run>/
# only; a draw seen there is only ever recovered. Before its first declared read the pod writes $D/started/v1-<digest>-<run>.json. stdout and the uploaded
# log carry counts and status only. Ends with STACKED-READ-DONE <status> (0 done, 1 failed, 2 the smoke stopped the job, 3 void: do not retry).
[ -f "${R2ENV:-/root/r2env.sh}" ] && source "${R2ENV:-/root/r2env.sh}"
export PATH=${VENV_BIN:-/root/venv/bin}:$PATH
THREADS=${THREADS:-8}
export OMP_NUM_THREADS=$THREADS MKL_NUM_THREADS=$THREADS
cd "${ST_REPO:-/root/work/Sign-Translator}" || { echo "STACKED-READ-DONE 1"; exit 1; }
set -uo pipefail
O=acquisition/2026-10-17-v1/youtube-asl-v1
D=$O/round20/stacked-read
TS=$(date -u +%Y%m%dT%H%M%SZ)
PHASE=${STK_PHASE:-none}
POD=${STK_POD:-}
RUN=${TS}p${POD:-x}
W=${WORK:-/root/stacked-read}
DEV=${DEVICE:-cuda}
T=scripts/stacked_read.py
WC=scripts/round20_word_cache.py
EXPECT_GPU=${EXPECT_GPU:-NVIDIA L40S}
BUDGET_SECONDS=${BUDGET_SECONDS:-172800}
STEP_TIMEOUT=${STEP_TIMEOUT:-1800}
CHECK_TIMEOUT=${CHECK_TIMEOUT:-3600}
CACHE_TIMEOUT=${CACHE_TIMEOUT:-21600}
RUN_TIMEOUT=${RUN_TIMEOUT:-7200}
CONTROL_TIMEOUT=${CONTROL_TIMEOUT:-900}
UPLOAD_TIMEOUT=${UPLOAD_TIMEOUT:-1200}
CONSENSUS_TIMEOUT=${CONSENSUS_TIMEOUT:-7200}
VERDICT_TIMEOUT=${VERDICT_TIMEOUT:-10800}
MIN_FREE_GB=${MIN_FREE_GB:-30}
LOG=$W/stacked_read.log
STARTED=$(date +%s)
LOGKEY=smoke-$RUN            # cache-$RUN for a cache-only run, $RUN once a declared read's preflight passes
OUT=$W/out/$RUN
R10=$O/round10-mixed-v1/manifest.json; R10SHA=ccfd10b8961e95523ac7938c84261c89f22c8ae786af961908fbeba21fa5647a
R14BSHA=710a3941dce4abf099a336705203a719f441c8cac5847b0e59ed7679d515eb7d
W14B=training-runs/tokens-rvq-d0b-prior-r14b-w14b/checkpoints/step-00030000.pt
# the official word-cache recipe (W5's caches): every draw's cache
RECIPE="--mix-key $R10 --mix-sha256 $R10SHA --checkpoint-key $W14B --generator-mix-sha256 $R14BSHA --recognizer-run sign-recognizer-v3d \
  --device $DEV --comp-a-job-file runpod/fleet/stacked_read.sh"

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
  echo "STACKED-READ-DONE $status"
  exit "$status"
}
trap finish EXIT
trap 'exit 143' TERM INT HUP
done_() { exit "$1"; }

case $PHASE in
  draws) case "$POD" in 0|1|2|3) ;; *) echo "ALERT STK_POD must be 0, 1, 2 or 3"; done_ 1 ;; esac ;;
  consensus|verdict) [ -z "$POD" ] || { echo "ALERT the $PHASE reads every pod's draws: no STK_POD"; done_ 1; }
                     [ "${SMOKE:-0}" = 0 ] || { echo "ALERT a smoke has no $PHASE"; done_ 1; } ;;
  *) echo "ALERT STK_PHASE must be draws, consensus or verdict"; done_ 1 ;;
esac
mkdir -p "$W/quiet" "$W/done" "$OUT" || done_ 1

if [ "$PHASE" = consensus ] || [ "$PHASE" = verdict ]; then
  [ -n "${STK_DECLARED:-}" ] || { alert "STK_DECLARED is not set"; done_ 1; }
  LOGKEY=$PHASE-$TS
  run plan --output-file "$W/$PHASE-plan.json" || { alert "plan refused"; done_ 1; }
  if [ "$PHASE" = consensus ]; then
    for g in 1 2 3 4; do
      if timeout -k 60 "$STEP_TIMEOUT" python -c "import sys; sys.path[:0]=['scripts']; from train_text_to_motion import make_store; \
sys.exit(0 if make_store('r2').exists('$D/consensus/group$g.json') else 1)"; then step echo "group $g: stored"; continue; fi
      mkdir -p "$W/consensus/$g" || done_ 1
      run_in "$CONSENSUS_TIMEOUT" consensus --group "$g" --declared-sha "$STK_DECLARED" --prefix "$D" --plan "$W/$PHASE-plan.json" --work-dir "$W/consensus-work" \
        --output-file "$W/consensus/$g/group$g.json" || { alert "group $g: consensus failed"; done_ 1; }
      run_in "$UPLOAD_TIMEOUT" upload --out-dir "$W/consensus/$g" --prefix "$D/consensus" || { alert "group $g: upload failed"; done_ 1; }
    done
    done_ 0
  fi
  run_in "$VERDICT_TIMEOUT" verdict --declared-sha "$STK_DECLARED" --prefix "$D" --output-file "$W/verdict/verdict.json"
  status=$?
  [ "$status" = 0 ] || [ "$status" = 2 ] || { alert "verdict failed"; done_ 1; }
  run_in "$UPLOAD_TIMEOUT" upload --out-dir "$W/verdict" --prefix "$D" || { alert "verdict upload failed"; done_ 1; }
  [ "$status" = 2 ] && { alert "the verdict is void"; done_ 3; }
  done_ 0
fi

guard || done_ 1
timeout -k 60 "$STEP_TIMEOUT" uv pip install -q 'transformers==4.57.6' sentencepiece || { alert "transformers install failed"; done_ 1; }   # W5's version
run inputs --expect-gpu "${EXPECT_GPU// /_}" --set-file "$W/set.json" --upload-set || { alert "the GPU, the set or the pins do not hold"; done_ 1; }

# cache K PREFIX ENTRIES SAMPLES CHOOSE: draw K's best-of-N cache of the listed entries, 4 shard processes, write-once and resumable per shard
cache() {
  local k=$1 prefix=$2 entries=$3 samples=$4 choose=$5 pids=() failed=0 q running ended=" " esha
  esha=$(sha_of "$entries")
  if timeout -k 60 "$STEP_TIMEOUT" python -c "import sys; sys.path[:0]=['scripts']; from train_text_to_motion import make_store; \
sys.exit(0 if make_store('r2').exists('$prefix/index.json') else 1)"; then step echo "draw $k: cache stored"; return 0; fi
  for s in 0 1 2 3; do
    OMP_NUM_THREADS=$(( THREADS / 4 > 0 ? THREADS / 4 : 1 )) timeout -k 60 "$CACHE_TIMEOUT" python $WC run --prefix "$prefix" $RECIPE \
      --entries-file "$entries" --entries-sha256 "$esha" --samples "$samples" --choose "$choose" --shards 4 --shard $s --draw "$k" \
      > "$W/quiet/cache-$k-$s.log" 2>&1 & pids+=($!)
  done
  while :; do       # the first failed shard stops the others at once (W5's pattern); a stored shard refuses again: a rerun resumes per shard
    running=0
    for q in "${pids[@]:-}"; do
      [ -n "$q" ] || continue
      case "$ended" in *" $q "*) continue ;; esac
      if kill -0 "$q" 2>/dev/null; then running=1; continue; fi
      wait "$q" || failed=1; ended="$ended$q "
    done
    if [ $failed = 1 ]; then for q in "${pids[@]:-}"; do [ -n "$q" ] && kill "$q" 2>/dev/null; done; break; fi
    [ $running = 0 ] && break
    sleep 10
  done
  wait
  step echo "draw $k: cache shards exit $failed" || true
  [ $failed = 0 ] || { alert "draw $k: a cache shard failed (logs on the pod); stored shards are kept"; return 1; }
  quiet "cache-merge-$k" "$STEP_TIMEOUT" python $WC merge --prefix "$prefix" --shards 4 || { alert "draw $k: cache merge failed"; return 1; }
  return 0
}
index_sha() {      # the stored cache index's SHA-256
  timeout -k 60 "$STEP_TIMEOUT" python -c "import sys, hashlib; sys.path[:0]=['scripts']; from train_text_to_motion import make_store; \
print(hashlib.sha256(make_store('r2').get('$1/index.json')).hexdigest())"
}

# read_draw K DIR PLAN ENTRIES CACHEPREFIX [--smoke] [--void-prefix V]: run, control (status 3: void)
read_draw() {
  local k=$1 dir=$2 plan=$3 entries=$4 cprefix=$5; shift 5
  local csha
  guard || return 1
  mkdir -p "$dir" || return 1
  csha=$(index_sha "$cprefix") || { alert "draw $k: no cache index"; return 1; }
  local smoke=(); [ "${1:-}" = --smoke ] && { smoke=(--smoke); shift; }
  quiet "run-draw$k-$RUN" "$RUN_TIMEOUT" python $T run-draw --draw "$k" --plan "$plan" --entries "$entries" --cache-key "$cprefix/index.json" \
    --cache-sha256 "$csha" --output-dir "$dir" --device "$DEV" ${smoke[@]+"${smoke[@]}"} || { alert "draw $k: the run failed"; return 1; }
  run_in "$CONTROL_TIMEOUT" control --draw "$k" --plan "$plan" --dir "$dir" --output-file "$dir/control.json" ${smoke[@]+"${smoke[@]}"} "$@"
  local control=$?
  [ "$control" != 3 ] || { alert "draw $k: its control did not hold: void, do not retry"; return 3; }
  [ "$control" = 0 ] || { alert "draw $k: the control did not run"; return 1; }
  return 0
}

# ---- smoke: a10's stored D20 read (motion and the blank only), then every composed path on 5 How2Sign c02 train sentences ------------
SMOKE_OUT=$W/out/smoke-$RUN
mkdir -p "$SMOKE_OUT" || done_ 2
run_in "$CHECK_TIMEOUT" smoke-check --output-file "$SMOKE_OUT/smoke-check.json" --device "$DEV"
code=$?
[ "$code" = 0 ] || { alert "this pod does not reproduce a10's stored composition or environment: it runs nothing else"; done_ 2; }
run entries --smoke --output-file "$SMOKE_OUT/entries.json" || { alert "smoke entries failed (gate.json stored?)"; done_ 2; }
run plan --smoke --output-file "$SMOKE_OUT/plan.json" || { alert "smoke plan failed"; done_ 2; }
cache 199 "$D/smoke/cache-$RUN" "$SMOKE_OUT/entries.json" 4 4 || { alert "smoke cache failed"; done_ 2; }
read_draw 199 "$SMOKE_OUT/draw199" "$SMOKE_OUT/plan.json" "$SMOKE_OUT/entries.json" "$D/smoke/cache-$RUN" --smoke || { alert "smoke failed"; done_ 2; }
run_in "$UPLOAD_TIMEOUT" upload --out-dir "$SMOKE_OUT" --prefix "$D/smoke/$RUN" || { alert "smoke upload failed"; done_ 2; }
if [ "${SMOKE:-0}" = 1 ]; then
  step echo "SMOKE done"
  done_ 0
fi

# ---- the declared read -----------------------------------------------------------------------------------------------------------
[ -n "${STK_DECLARED:-}" ] || { alert "STK_DECLARED is not set: no declared read without the declared rule's SHA-256"; done_ 1; }
run entries --output-file "$W/entries.json" --store-key "$D/inputs/entries.json" || { alert "entries refused (gate.json, or other stored entries)"; done_ 1; }
abandoned=()
[ -n "${ABANDONED_RUNS:-}" ] && read -r -a abandoned <<< "$ABANDONED_RUNS" && abandoned=(--abandoned-run "${abandoned[@]}")
cause=()
[ -n "${RERUN_CAUSE:-}" ] && cause=(--rerun-cause "$RERUN_CAUSE")
recover=()
[ -n "${RECOVER_DRAWS:-}" ] && read -r -a recover <<< "$RECOVER_DRAWS" && recover=(--recover "${recover[@]}")
run preflight --declared-sha "$STK_DECLARED" --prefix "$D" --pod "$POD" --out-dir "$OUT" --todo-file "$W/todo.txt" ${cause[@]+"${cause[@]}"} \
  ${abandoned[@]+"${abandoned[@]}"} ${recover[@]+"${recover[@]}"} || { alert "preflight refused"; done_ 1; }
TODO=$(cat "$W/todo.txt")
if [ "${STK_CACHE_ONLY:-0}" = 1 ]; then          # caches only: no instrument reads a fresh sentence; logged apart from declared reads
  LOGKEY=cache-$RUN
  for k in $TODO; do
    guard || done_ 1
    cache "$k" "$D/caches/draw$k" "$W/entries.json" 16 4,8,16 || done_ 1
  done
  step echo "pod $POD: caches of $(echo $TODO | wc -w) draws stored"
  done_ 0
fi
run plan --output-file "$W/plan.json" || { alert "plan refused: a lever's verdict is not stored"; done_ 1; }
LOGKEY=$RUN
for src in ${RECOVER_DRAWS:-}; do
  k=${src##*/draw}
  run_in "$UPLOAD_TIMEOUT" recover-draw --declared-sha "$STK_DECLARED" --preflight-file "$OUT/preflight.json" --prefix "$D" --from "$src" \
    --draw "$k" --plan "$W/plan.json" --out-dir "$W/recover" --void-prefix "$D/void"
  code=$?
  [ "$code" = 3 ] && { alert "draw $k: its control did not hold: the read is void; not retried"; done_ 3; }
  [ "$code" = 0 ] || { alert "recovery of $src ended $code"; done_ "$code"; }
done
if [ -n "$TODO" ]; then
  run start --prefix "$D" --run "$RUN" --out-dir "$OUT" || { alert "the start marker refused"; done_ 1; }
fi
cp "$W/plan.json" "$OUT/plan.json" || done_ 1
for k in $TODO; do
  run others --prefix "$D" --run "$RUN" || { alert "the read is void: this pod stops"; done_ 1; }
  guard || done_ 1
  cache "$k" "$D/caches/draw$k" "$W/entries.json" 16 4,8,16 || done_ 1
  read_draw "$k" "$OUT/draw$k" "$W/plan.json" "$W/entries.json" "$D/caches/draw$k" --void-prefix "$D/void"
  status=$?
  if [ "$status" = 3 ]; then                     # the failed draw is promoted (control.json reproduced=false): the verdict is written void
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
