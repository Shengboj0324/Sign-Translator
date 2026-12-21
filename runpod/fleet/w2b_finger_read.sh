#!/bin/bash
# w2b_finger_read.sh — W2(b): the finger filters E (5 Hz, 4th order) and W (1.9 Hz, 1st order) on W5's 24 stored word draws (9-32), paired with
# the unfiltered base form in the same run, read by instrument v1 and recogniser v2 (scripts/w2b_finger_read.py; rule reports/w2b_finger_rule.md).
# Eval only: nothing trains, nothing generates (the caches are W5's, as stored).
#
#   W2B_PHASE=draws W2B_POD=<0|1> SMOKE=1 bash runpod/fleet/w2b_finger_read.sh                 the smoke only: a10's stored cache (none of the 24 draws), the set's first 5 sentences
#   W2B_PHASE=draws W2B_POD=<0|1> W2B_DECLARED=<sha256 of reports/w2b_finger_rule.md> bash ...  the smoke, then the pod's draws (pod 0: 9-20, pod 1: 21-32)
#   W2B_PHASE=verdict W2B_DECLARED=<sha> bash ...                                              after both pods: the verdict (CPU is enough), verdict.json last
#   RERUN_CAUSE="<what was wrong, what the new code changes>"     needed after any void or any earlier declared run of this pod (its start marker or log)
#   ABANDONED_RUNS="<UTC>p<pod> ..."     runs whose start marker has no log because their pod is gone; verify it first (runpodctl get pod <id>) and record
#                                        "pod <id>" in RERUN_CAUSE
#   RECOVER_DRAWS="partial/<UTC>p<pod>/draw<K> | draws/draw<K> ..."   draws whose first read stands (a shard stored under partial/, or a cut upload under
#                                        draws/ without control.json): named to the declared preflight, then finished from it, never read again
#
# The base arm is W5's verdict's (its adopted arm, or the official form if it adopts none or is void); no W5 verdict stored, no declared read. Request
# ONE NVIDIA L40S per pod (GPU_STRICT=1 GPU="NVIDIA L40S"; `inputs` refuses any other type), at most two pods, started only after W5's pods are gone
# (two pods $2.22/h at $1.11/h, inside the $6/h budget). BUDGET_SECONDS (default 7 h) is checked before every draw. Every step has its own timeout: a
# draw's run RUN_TIMEOUT 1 h 30 min, its merge MERGE_TIMEOUT 20 min, its control CONTROL_TIMEOUT 15 min, each upload UPLOAD_TIMEOUT 10 min, the verdict
# VERDICT_TIMEOUT 1 h, other steps STEP_TIMEOUT 30 min, each plus a 60 s kill grace.
# Estimated (not measured on a pod): about 20-25 min per draw (240 sentences, nine forms read by v1 and spotted by v2), 12 draws per pod: about
# 4.5-5.5 h and $5-6 per pod, about $10-12 for both; true worst case (a run started just under the budget runs RUN_TIMEOUT more, then merge,
# control and uploads): about 9.5 h, about $10.50 per pod.
# Per draw: the run (its output to the pod's disk only), the merge, the control against W5's stored shard of that draw and arm (a miss: a void marker,
# status 3: the failed draw is still promoted to $D/draws/draw<K>/ with its control.json, so the verdict is written void; not retried); then the
# draw's files go to $D/draws/draw<K>/ in order, control.json last, write-once. Before each draw the pod stops on any void marker or a failure
# marker of the other pod's latest run ($D/failed/<run>.json, written by a declared run that ends non-zero). A failure uploads
# the run's unfinished work to $D/partial/<run>/ only. A draw whose control.json stands is final and never read again; a draw with a shard under
# partial/ was seen and is only ever recovered. Before its first declared draw the pod writes the write-once marker $D/started/v1-<digest>-<run>.json.
# Outcome figures (likelihoods, BLEU, recalls, speeds) are never printed: stdout and the uploaded log carry counts and status only; the runs' and
# merges' own output stays in $W/quiet/ on the pod. The log is $D/logs/smoke-<run>.log until the declared rule's preflight passes, then
# $D/logs/<run>.log. Ends with W2B-FINGER-READ-DONE <status> (0 done, 1 failed, 2 the smoke stopped the job, 3 void: do not retry).
[ -f "${R2ENV:-/root/r2env.sh}" ] && source "${R2ENV:-/root/r2env.sh}"
export PATH=${VENV_BIN:-/root/venv/bin}:$PATH
THREADS=${THREADS:-8}
export OMP_NUM_THREADS=$THREADS MKL_NUM_THREADS=$THREADS
cd "${ST_REPO:-/root/work/Sign-Translator}" || { echo "W2B-FINGER-READ-DONE 1"; exit 1; }
set -uo pipefail
O=acquisition/2026-10-17-v1/youtube-asl-v1
D=$O/round20/w2b-fingers
TS=$(date -u +%Y%m%dT%H%M%SZ)
PHASE=${W2B_PHASE:-none}
POD=${W2B_POD:-}
RUN=${TS}p${POD:-x}
W=${WORK:-/root/w2b-finger-read}
DEV=${DEVICE:-cuda}
T=scripts/w2b_finger_read.py
CE=scripts/round15_compose_eval.py
EXPECT_GPU=${EXPECT_GPU:-NVIDIA L40S}
BUDGET_SECONDS=${BUDGET_SECONDS:-25200}
STEP_TIMEOUT=${STEP_TIMEOUT:-1800}
RUN_TIMEOUT=${RUN_TIMEOUT:-5400}
MERGE_TIMEOUT=${MERGE_TIMEOUT:-1200}
CONTROL_TIMEOUT=${CONTROL_TIMEOUT:-900}
UPLOAD_TIMEOUT=${UPLOAD_TIMEOUT:-600}
VERDICT_TIMEOUT=${VERDICT_TIMEOUT:-3600}
MIN_FREE_GB=${MIN_FREE_GB:-20}
LOG=$W/w2b_finger_read.log
STARTED=$(date +%s)
LOGKEY=smoke-$RUN          # becomes $RUN once the declared rule's preflight passes
OUT=$W/out/$RUN
R10=$O/round10-mixed-v1/manifest.json; R10SHA=ccfd10b8961e95523ac7938c84261c89f22c8ae786af961908fbeba21fa5647a
SETKEY=$D/inputs/d20-nonrater.json; SETSHA=6aab179407b0f5cf878e1735bd8cfe720b6a95ee7de315b77b8b77d09065cb97
MODEL=42389ca48d48ac9923843557d66cd3e98c0faf0d5df54a3d5752ddb41f4e6f21
# W5's list (runpod/fleet/w5_variants.sh BASE) on the non-rater set, with both finger filters as paired report forms
LIST="--mix-key $R10 --mix-sha256 $R10SHA --sentences-key $SETKEY --sentences-sha256 $SETSHA \
  --selection stage1 --timing sign-fitted --expect-model-sha256 $MODEL --likelihood --device $DEV \
  --variants core_crossfade --recognizer-run sign-recognizer-v2 --predicted-duration --expect-duration-model=-0.083,0.3691,18289 \
  --wrist-span-read --finger-filter-report 5,4 --finger-filter-report 1.9,1"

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
# quiet NAME LIMIT ARGS...: a compose run or merge, its output (figures) to the pod's disk only; the log gets its exit status
quiet() {
  local name=$1 limit=$2; shift 2
  timeout -k 60 "$limit" python $CE "$@" > "$W/quiet/$name.log" 2>&1
  local code=$?
  step echo "$name: exit $code" || true
  return "$code"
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
  if [ "$status" != 0 ] && [ "$PHASE" = draws ] && [ "$LOGKEY" = "$RUN" ]; then      # a declared run that failed: the other pod stops at its next draw
    timeout -k 60 "$UPLOAD_TIMEOUT" python $T mark-failed --prefix "$D" --run "$RUN" --status "$status" || alert "failure marker not written"
  fi
  if [ "$status" != 0 ] && [ -d "$OUT" ] && [ "$PHASE" = draws ]; then
    timeout -k 60 "$UPLOAD_TIMEOUT" python $T upload --partial --out-dir "$OUT" --prefix "$D/partial/$RUN" || alert "partial upload failed"
  fi
  timeout -k 60 "$UPLOAD_TIMEOUT" python $T upload-log --file "$LOG" --key "$D/logs/$LOGKEY.log" || echo "ALERT log upload failed"
  echo "W2B-FINGER-READ-DONE $status"
  exit "$status"
}
trap finish EXIT
trap 'exit 143' TERM INT HUP
done_() { exit "$1"; }

case $PHASE in
  draws) case "$POD" in 0|1) ;; *) echo "ALERT W2B_POD must be 0 or 1"; done_ 1 ;; esac ;;
  verdict) [ -z "$POD" ] || { echo "ALERT the verdict reads both pods' draws: no W2B_POD"; done_ 1; }; [ "${SMOKE:-0}" = 0 ] || { echo "ALERT a smoke has no verdict"; done_ 1; } ;;
  *) echo "ALERT W2B_PHASE must be draws or verdict"; done_ 1 ;;
esac
mkdir -p "$W/quiet" "$W/done" "$OUT" || done_ 1

if [ "$PHASE" = verdict ]; then
  [ -n "${W2B_DECLARED:-}" ] || { alert "W2B_DECLARED is not set: no verdict without the declared rule's SHA-256"; done_ 1; }
  LOGKEY=verdict-$TS
  run_in "$VERDICT_TIMEOUT" verdict --declared-sha "$W2B_DECLARED" --prefix "$D" --output-file "$W/verdict/verdict.json"
  status=$?
  [ "$status" = 0 ] || [ "$status" = 2 ] || { alert "verdict failed"; done_ 1; }
  run_in "$UPLOAD_TIMEOUT" upload --out-dir "$W/verdict" --prefix "$D" || { alert "verdict upload failed"; done_ 1; }
  [ "$status" = 2 ] && { alert "the verdict is void"; done_ 3; }
  done_ 0
fi

guard || done_ 1
timeout -k 60 "$STEP_TIMEOUT" uv pip install -q 'transformers==4.57.6' sentencepiece || { alert "transformers install failed"; done_ 1; }   # W5's version
run inputs --expect-gpu "${EXPECT_GPU// /_}" --set-file "$W/set.json" --upload-set || { alert "the GPU, the set or the pins do not hold"; done_ 1; }

# read_draw K DIR CLIPS PLAN: the run, its merge, its control (status 3: void)
read_draw() {
  local k=$1 dir=$2 clips=$3 plan=$4 void=$5 ck cs
  guard || return 1
  mkdir -p "$dir" || return 1
  ck=$(eval echo "\${CACHE_KEY_$k:-}"); cs=$(eval echo "\${CACHE_SHA_$k:-}")
  [ -n "$ck" ] && [ -n "$cs" ] || { alert "draw $k: not in the plan"; return 1; }
  quiet "run-draw$k-$RUN" "$RUN_TIMEOUT" run $LIST $BASE_OPTIONS --clips "$clips" --word-cache-key "$ck" --word-cache-sha256 "$cs" \
    --word-cache-n 16 --output-file "$dir/run-$RUN-shard0.json" || { alert "draw $k: the run failed"; return 1; }
  quiet "merge-draw$k-$RUN" "$MERGE_TIMEOUT" merge --report-only --shard-files "$dir/run-$RUN-shard0.json" --output-file "$dir/run-$RUN.json" \
    || { alert "draw $k: the merge failed"; return 1; }
  run_in "$CONTROL_TIMEOUT" control --shard "$dir/run-$RUN-shard0.json" --draw "$k" --plan "$plan" --output-file "$dir/control.json" $void
  local control=$?
  [ "$control" != 3 ] || { alert "draw $k: the base form does not reproduce W5's read: void, do not retry"; return 3; }
  [ "$control" = 0 ] || { alert "draw $k: the control did not run"; return 1; }
  return 0
}

# ---- smoke: none of the 24 draws: a10's stored cache ("draw 0") on the set's first 5 sentences, against a10's stored shard -----
SMOKE_OUT=$W/out/smoke-$RUN
run plan --smoke --output-file "$SMOKE_OUT/plan.json" --sh-file "$W/smoke-plan.sh" || { alert "smoke plan failed"; done_ 2; }
source "$W/smoke-plan.sh" || done_ 2
read_draw 0 "$SMOKE_OUT/draw0" 5 "$SMOKE_OUT/plan.json" "" || { alert "smoke failed"; done_ 2; }
run_in "$UPLOAD_TIMEOUT" upload --out-dir "$SMOKE_OUT" --prefix "$D/smoke/$RUN" || { alert "smoke upload failed"; done_ 2; }
if [ "${SMOKE:-0}" = 1 ]; then
  step echo "SMOKE done"
  done_ 0
fi

# ---- the pod's draws, only under the declared rule --------------------------------------------------------------------------
[ -n "${W2B_DECLARED:-}" ] || { alert "W2B_DECLARED is not set: no declared read without the declared rule's SHA-256"; done_ 1; }
run plan --output-file "$W/plan.json" --sh-file "$W/plan.sh" || { alert "plan refused (W5's verdict)"; done_ 1; }
source "$W/plan.sh" || done_ 1
abandoned=()
[ -n "${ABANDONED_RUNS:-}" ] && read -r -a abandoned <<< "$ABANDONED_RUNS" && abandoned=(--abandoned-run "${abandoned[@]}")
cause=()
[ -n "${RERUN_CAUSE:-}" ] && cause=(--rerun-cause "$RERUN_CAUSE")
recover=()
[ -n "${RECOVER_DRAWS:-}" ] && read -r -a recover <<< "$RECOVER_DRAWS" && recover=(--recover "${recover[@]}")
run preflight --declared-sha "$W2B_DECLARED" --prefix "$D" --pod "$POD" --out-dir "$OUT" --todo-file "$W/todo.txt" ${cause[@]+"${cause[@]}"} \
  ${abandoned[@]+"${abandoned[@]}"} ${recover[@]+"${recover[@]}"} || { alert "preflight refused"; done_ 1; }
LOGKEY=$RUN
for src in ${RECOVER_DRAWS:-}; do                  # first reads that stand (partial/<run>/draw<K>, or a cut draws/draw<K>): finished, never read again
  k=${src##*/draw}
  run_in "$MERGE_TIMEOUT" recover-draw --declared-sha "$W2B_DECLARED" --preflight-file "$OUT/preflight.json" --prefix "$D" --from "$src" \
    --draw "$k" --plan "$W/plan.json" --out-dir "$W/recover" --void-prefix "$D/void"
  code=$?
  [ "$code" = 3 ] && { alert "draw $k: its control did not reproduce W5's read: the read is void; not retried"; done_ 3; }
  [ "$code" = 0 ] || { alert "recovery of $src ended $code"; done_ "$code"; }
done
TODO=$(cat "$W/todo.txt")
if [ -n "$TODO" ]; then
  run start --prefix "$D" --run "$RUN" --out-dir "$OUT" || { alert "the start marker refused"; done_ 1; }
fi
cp "$W/plan.json" "$OUT/plan.json" || done_ 1
for k in $TODO; do
  run others --prefix "$D" --run "$RUN" || { alert "the read is void or the other pod failed: this pod stops"; done_ 1; }
  read_draw "$k" "$OUT/draw$k" 240 "$W/plan.json" "--void-prefix $D/void"
  status=$?
  if [ "$status" = 3 ]; then                     # the failed draw is promoted (control.json with reproduced=false), so the verdict is written void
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
