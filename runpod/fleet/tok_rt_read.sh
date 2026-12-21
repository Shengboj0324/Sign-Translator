#!/bin/bash
# tok_rt_read.sh — GPU evaluation pod: what d2's round trip costs real monocular signing and stitched real words at predicted timing, on v1, its parent and the mirror (scripts/tok_rt_read.py; rule reports/tok_rt_rule.md). Eval only: nothing trains.
#
#   SMOKE=1 bash runpod/fleet/tok_rt_read.sh                            the smoke only: 5 c02 train clips (and the first 5 D20 sentences' stored words) through every build, form and instrument
#   TOK_DECLARED=<sha256 of reports/tok_rt_rule.md> bash runpod/fleet/tok_rt_read.sh     the smoke, then D20
#   RERUN_CAUSE="<what was wrong, what the new code changes>"     needed after any void or any seen v1 read (its artifacts under $D/partial/, a start marker under $D/started/, a declared
#                                                                 job's log under $D/logs/), written once; a rerun is the same code in the same environment record and its v1 reproduces its first forms
#   ABANDONED_RUNS="<UTC> ..."     runs whose v1 start marker (or recovery marker) has no log because their pod is gone (a marker without a log may still be running: refused otherwise).
#                                 Before naming one, verify its pod is gone (runpodctl get pod <id>, or the API) and record "pod <id>" in RERUN_CAUSE; the code refuses a cause without it
#   TOK_DECLARED=<sha> RECOVER_FROM=partial/<UTC> bash runpod/fleet/tok_rt_read.sh     v1's first read is complete there: merge, check and verdict from its stored forms, no v1 re-read;
#                                                                                       (the earliest complete run). The parent and the mirror are read fresh only if no partial/ run
#                                                                                       holds any artifact of theirs; else the first standing report is reused, or it is carried failed or void
#
# Request ONE NVIDIA L40S (the stored reads were read on one; `inputs` refuses any other type), at most $5/h all in. BUDGET_SECONDS (default 3 h) is checked before every spending step. Every step has
# its own timeout (reads READ_TIMEOUT 1 h, builds BUILD_TIMEOUT 1 h, control CONTROL_TIMEOUT 15 min, merge, check and verdict MERGE_TIMEOUT 10 min each, every upload UPLOAD_TIMEOUT 10 min, each plus a
# 60 s kill grace). True worst case: a read started just under the budget runs 1 h more, then control or merge and check, the verdict and the uploads: about 4.5-5 h, about $5.00-5.55 at $1.11/h.
# Estimated (not measured on a pod): builds 20-25 min (6 processes), about 40 min of reads per instrument, about 3 h and $2.60-3.90 in all; v1 and the parent finish by about 2.2 h, so the budget would
# cut the mirror (report only; the parent decides condition 4) first. A full run refuses unless TOK_DECLARED is the SHA-256 of the committed, declared rule.
# Builds first (monocular, official composition, oracle draws 1-4; BUILD_PROCS at a time): a build whose control misses voids the whole read (status 3), nothing is read. Then v1 reads first. Per
# instrument: its control forms, then its control (a miss voids that instrument's read, status 3, and no new form follows on it), then the new forms, merge and check.
# A void v1 stops the job (status 3): v1 decides, so nothing follows. A void or failed parent or mirror is recorded and the job goes on; the verdict names it, and the job ends with status 3 (void) or 1
# (failed) after uploading. Built states stay on this pod's disk ($W/built, $W/smoke-built) and are never uploaded; their indexes (hashes, rows, controls) are. The pod is deleted after the job.
# Every upload goes in one order: v1's forms, v1's control, the other instruments' forms and controls, builds, reports, and verdict.json last as the commit key.
# A recovery's final upload skips keys already stored byte for byte (an interrupted final upload) and refuses any that differs. A declared read is exactly INSTRUMENTS="v1 parent mirror".
# Outputs are write-once under $D; a failure (a void or failed build included) uploads the work so far to $D/partial/<UTC>/ only. Preflight refuses if any key stands under $D outside smoke/,
# partial/, logs/, void/ and started/. Before v1's first new form the job writes the write-once marker $D/started/v1-<digest>-<UTC>.json (a second pod refuses while it stands).
# Outcome figures (BLEU, NLL, ΔO, ΔR, q) are never printed: stdout and the log carry counts and status only; the numbers stay in the reports. The log is $D/logs/smoke-<UTC>.log until the
# declared rule's preflight passes, then $D/logs/<UTC>.log (a declared job's log counts as a seen v1 read). Ends with TOK-RT-READ-DONE <status> (0 done, 1 failed, 2 the smoke stopped the job, 3 a read is void: do not retry).
[ -f "${R2ENV:-/root/r2env.sh}" ] && source "${R2ENV:-/root/r2env.sh}"
export PATH=${VENV_BIN:-/root/venv/bin}:$PATH
THREADS=${THREADS:-8}
export OMP_NUM_THREADS=$THREADS MKL_NUM_THREADS=$THREADS
cd "${ST_REPO:-/root/work/Sign-Translator}" || { echo "TOK-RT-READ-DONE 1"; exit 1; }
set -uo pipefail
O=acquisition/2026-10-17-v1/youtube-asl-v1
D=$O/round20/tok-rt-read
TS=$(date -u +%Y%m%dT%H%M%SZ)
W=${WORK:-/root/tok-rt-read}
DEV=${DEVICE:-cuda}
T=scripts/tok_rt_read.py
EXPECT_GPU=${EXPECT_GPU:-NVIDIA L40S}
INSTRUMENTS=${INSTRUMENTS:-v1 parent mirror}
[ "${INSTRUMENTS%% *}" = v1 ] || { echo "ALERT v1 must read first"; echo "TOK-RT-READ-DONE 1"; exit 1; }
BUDGET_SECONDS=${BUDGET_SECONDS:-10800}
STEP_TIMEOUT=${STEP_TIMEOUT:-1800}
READ_TIMEOUT=${READ_TIMEOUT:-3600}
BUILD_TIMEOUT=${BUILD_TIMEOUT:-3600}
CONTROL_TIMEOUT=${CONTROL_TIMEOUT:-900}
MERGE_TIMEOUT=${MERGE_TIMEOUT:-600}
UPLOAD_TIMEOUT=${UPLOAD_TIMEOUT:-600}
BUILD_PROCS=${BUILD_PROCS:-6}
MIN_FREE_GB=${MIN_FREE_GB:-20}
MODEL=$W/model.json
LOG=$W/tok_rt_read.log
STARTED=$(date +%s)
LOGKEY=smoke-$TS          # becomes $TS once the declared rule's preflight passes
COMMON="--device $DEV --threads $THREADS --instrument-cache $W/instrument --nll-group 4"
PARTS_LIST="monocular official oracle:1 oracle:2 oracle:3 oracle:4"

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
run_read() { step timeout -k 60 "$READ_TIMEOUT" python $T read "$@"; }

# the budget and the disk, checked before every spending step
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
  if [ "$status" != 0 ] && [ -d "$W/out" ]; then
    timeout -k 60 "$UPLOAD_TIMEOUT" python $T upload --partial --out-dir "$W/out" --prefix "$D/partial/$TS" || alert "partial upload failed"
  fi
  timeout -k 60 "$UPLOAD_TIMEOUT" python $T upload-log --file "$LOG" --key "$D/logs/$LOGKEY.log" || echo "ALERT log upload failed"
  echo "TOK-RT-READ-DONE $status"
  exit "$status"
}
trap finish EXIT
trap 'exit 143' TERM INT HUP
done_() { exit "$1"; }

# every build, BUILD_PROCS at a time, one log each: status 3 if any build's control missed (void), 1 if any failed otherwise, else 0
builds() {
  local built=$1 sums=$2 smoke=$3 void=$4 status=0 code part draw name pid
  local pids=() names=()
  guard || return 1
  mkdir -p "$sums" || return 1
  for part in $PARTS_LIST; do
    draw=""; name=$part
    case "$part" in oracle:*) draw="--draw ${part#oracle:}"; name="oracle-${part#oracle:}"; part=oracle ;; esac
    OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 timeout -k 60 "$BUILD_TIMEOUT" python $T build --part "$part" $draw --model-file "$MODEL" --built "$built" --summary-file "$sums/build-$name.json" \
      $void $smoke --device "$DEV" --threads 1 > "$W/build-$name-$TS.log" 2>&1 &
    pids+=("$!"); names+=("$name")
    if [ "${#pids[@]}" -ge "$BUILD_PROCS" ]; then
      wait "${pids[0]}"; code=$?
      step cat "$W/build-${names[0]}-$TS.log" || true
      [ "$code" = 0 ] || { alert "build ${names[0]} ended $code"; [ "$code" = 3 ] && status=3; [ "$status" = 3 ] || status=1; }
      pids=("${pids[@]:1}"); names=("${names[@]:1}")
    fi
  done
  while [ "${#pids[@]}" -gt 0 ]; do
    wait "${pids[0]}"; code=$?
    step cat "$W/build-${names[0]}-$TS.log" || true
    [ "$code" = 0 ] || { alert "build ${names[0]} ended $code"; [ "$code" = 3 ] && status=3; [ "$status" = 3 ] || status=1; }
    pids=("${pids[@]:1}"); names=("${names[@]:1}")
  done
  return "$status"
}

# one instrument: control forms, control (status 3 voids it), the new forms, merge, check
instrument() {
  local name=$1 dir=$2 built=$3 smoke=$4 report=$5
  guard || return 1
  run_read --instrument "$name" --forms control --built "$built" --out-dir "$dir" --resume $smoke $COMMON || { alert "$name: control forms failed"; return 1; }
  run_in "$CONTROL_TIMEOUT" control --instrument "$name" --out-dir "$dir" --void-prefix "$D/void"
  local control=$?
  [ "$control" != 3 ] || { alert "$name: the control failed: its read is void, do not retry"; return 3; }
  [ "$control" = 0 ] || { alert "$name: the control did not run"; return 1; }
  guard || return 1
  if [ "$name" = v1 ] && [ -z "$smoke" ]; then          # the write-once start marker, before v1's first new form: a second pod refuses while it stands
    run start --prefix "$D" --run "$TS" --rerun-file "$R/rerun.json" || { alert "v1: the start marker refused"; return 1; }
  fi
  run_read --instrument "$name" --forms new --built "$built" --out-dir "$dir" --resume $smoke $COMMON || { alert "$name: the new forms failed"; return 1; }
  if [ "$name" = v1 ] && [ -z "$smoke" ]; then          # a rerun's v1 against its first stored forms (rerun.json): a miss voids v1; else the first forms are used
    run_in "$CONTROL_TIMEOUT" first-forms --out-dir "$dir" --rerun-file "$R/rerun.json" --void-prefix "$D/void"
    local first=$?
    [ "$first" != 3 ] || { alert "v1's rerun does not reproduce its first stored forms: its read is void, do not retry"; return 3; }
    [ "$first" = 0 ] || { alert "v1: the first-forms check did not run"; return 1; }
  fi
  run_in "$MERGE_TIMEOUT" merge --instrument "$name" --out-dir "$dir" --output-file "$report" || { alert "$name: merge failed"; return 1; }
  run_in "$MERGE_TIMEOUT" check --report "$report" || { alert "$name: check failed: its report stands, read it as broken"; return 1; }
  return 0
}

mkdir -p "$W/out" "$W/instrument" || done_ 1
guard || done_ 1
timeout -k 60 "$STEP_TIMEOUT" uv pip install -q 'transformers==4.57.6' sentencepiece || { alert "transformers install failed"; done_ 1; }   # the version of the stored D20 reads
run inputs --expect-gpu "${EXPECT_GPU// /_}" --model-file "$MODEL" || { alert "the GPU or the pins do not hold"; done_ 1; }

# ---- smoke: c02 train clips (and the first 5 D20 sentences' stored words) through every build, form and instrument ---------------
S=$W/out/smoke-$TS
builds "$W/smoke-built" "$S/build" "--smoke-train 5" "" || { alert "smoke builds failed"; done_ 2; }
reports=()
for name in $INSTRUMENTS; do
  instrument "$name" "$S/$name" "$W/smoke-built" "--smoke-train 5" "$S/report-$name.json" || { alert "smoke of $name failed"; done_ 2; }
  reports+=("$S/report-$name.json")
done
run_in "$MERGE_TIMEOUT" verdict --reports "${reports[@]}" --builds "$S"/build/*.json --output-file "$S/verdict.json" || { alert "smoke verdict failed"; done_ 2; }
run_in "$UPLOAD_TIMEOUT" upload --out-dir "$S" --prefix "$D/smoke/$TS" || { alert "smoke upload failed"; done_ 2; }
if [ "${SMOKE:-0}" = 1 ]; then
  step echo "SMOKE done"
  done_ 0
fi

# ---- the read: D20, only under the declared rule ----------------------------------------------------------------------------------
[ -n "${TOK_DECLARED:-}" ] || { alert "TOK_DECLARED is not set: no full read without the declared rule's SHA-256"; done_ 1; }
[ "$INSTRUMENTS" = "v1 parent mirror" ] || { alert "INSTRUMENTS is '$INSTRUMENTS': a declared read is exactly 'v1 parent mirror'"; done_ 1; }
abandoned=()
[ -n "${ABANDONED_RUNS:-}" ] && read -r -a abandoned <<< "$ABANDONED_RUNS" && abandoned=(--abandoned-run "${abandoned[@]}")
R=$W/out/d20
if [ -n "${RECOVER_FROM:-}" ]; then
  # v1's first read is complete under $D/$RECOVER_FROM: it stands. Its stored forms are merged, checked and decided; v1 is not read again
  LOGKEY=$TS                                            # before the plan writes its recovery marker, so the marker's run always has its log
  run recover --plan --from "$RECOVER_FROM" --prefix "$D" --final-key "$D/verdict.json" --declared-sha "$TOK_DECLARED" --out-dir "$R" --missing-file "$W/missing.txt" \
    --run "$TS" ${abandoned[@]+"${abandoned[@]}"} ${RERUN_CAUSE:+--cause "$RERUN_CAUSE"} || { alert "recover refused"; done_ 1; }
  voids=()
  fails=()
  missing=$(cat "$W/missing.txt")
  if [ -n "$missing" ]; then                            # no artifact of theirs anywhere: read fresh (the parent decides condition 4, the mirror is report only); a void or failed one is named
    builds "$W/built" "$R/build-fresh" "" ""
    status=$?
    for name in $missing; do
      if [ "$status" = 0 ]; then
        instrument "$name" "$R/$name" "$W/built" "" "$R/report-$name.json"
        code=$?
      else
        code=$status
      fi
      [ "$code" = 0 ] || { [ "$code" = 3 ] && voids+=("$name") || fails+=("$name"); alert "$name: not read (status $code): named in the verdict"; }
    done
  fi
  run_in "$MERGE_TIMEOUT" recover --from "$RECOVER_FROM" --prefix "$D" --final-key "$D/verdict.json" --declared-sha "$TOK_DECLARED" --out-dir "$R" \
    --void ${voids[@]+"${voids[@]}"} --failed ${fails[@]+"${fails[@]}"} || { alert "recover failed"; done_ 1; }
  run_in "$UPLOAD_TIMEOUT" upload --resume --out-dir "$R" --prefix "$D" || { alert "upload failed"; done_ 1; }
  step echo "recovered from $RECOVER_FROM; spent $(( $(date +%s) - STARTED )) s of $BUDGET_SECONDS"
  [ "${#voids[@]}" = 0 ] || done_ 3
  [ "${#fails[@]}" = 0 ] || done_ 1
  done_ 0
fi
cause=()
[ -n "${RERUN_CAUSE:-}" ] && cause=(--rerun-cause "$RERUN_CAUSE")
run preflight --final-key "$D/verdict.json" --void-prefix "$D/void" --prefix "$D" --out-dir "$R" --declared-sha "$TOK_DECLARED" ${cause[@]+"${cause[@]}"} ${abandoned[@]+"${abandoned[@]}"} \
  || { alert "preflight refused"; done_ 1; }
LOGKEY=$TS
builds "$W/built" "$R/build" "" "--void-prefix $D/void"
status=$?
if [ "$status" != 0 ]; then
  [ "$status" = 3 ] && alert "a build's control missed: the whole read is void, do not retry"
  done_ "$status"           # the exit trap uploads the work so far to $D/partial/$TS only
fi
reports=()
voids=()
fails=()
for name in $INSTRUMENTS; do
  instrument "$name" "$R/$name" "$W/built" "" "$R/report-$name.json"
  status=$?
  if [ "$status" = 0 ]; then
    reports+=("$R/report-$name.json")
  elif [ "$name" = v1 ]; then
    alert "v1's read did not finish (status $status): v1 decides, so nothing follows"
    done_ "$status"
  elif [ "$status" = 3 ]; then
    alert "$name's read is void: reported void, v1's outcome stands"
    voids+=("$name")
  else
    alert "$name's read failed (status $status): reported failed, v1's outcome stands"
    fails+=("$name")
  fi
done
run_in "$MERGE_TIMEOUT" verdict --reports "${reports[@]}" --void ${voids[@]+"${voids[@]}"} --failed ${fails[@]+"${fails[@]}"} --builds "$R"/build/*.json --output-file "$R/verdict.json" || { alert "verdict failed"; done_ 1; }
run_in "$UPLOAD_TIMEOUT" upload --out-dir "$R" --prefix "$D" || { alert "upload failed"; done_ 1; }
step echo "spent $(( $(date +%s) - STARTED )) s of $BUDGET_SECONDS"
[ "${#voids[@]}" = 0 ] || done_ 3
[ "${#fails[@]}" = 0 ] || done_ 1
done_ 0
