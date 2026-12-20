#!/bin/bash
# w3_read.sh — GPU evaluation pod: does real D20 with SignAvatars' hands read like two-view or like monocular, on v1, its parent and the mirror (scripts/w3_read.py)? Report only: real forms only, nothing trains.
#
#   SMOKE=1 bash runpod/fleet/w3_read.sh                      the smoke only: 5 c02 train clips through every step and instrument
#   W3_DECLARED=<sha256 of reports/w3_read_rule.md> bash runpod/fleet/w3_read.sh    the smoke, then D20
#
# Request ONE NVIDIA L40S (the mirror's and v1's stored forms were read on one; `inputs` refuses any other type), at most $5/h all in. BUDGET_SECONDS (default 3 h) is checked before every step; a step
# started just under it can run READ_TIMEOUT (1 h) more, so the worst case is 4 h, about $3.50 at the L40S's ~$0.86/h. A full run refuses unless W3_DECLARED is the SHA-256 of the committed, non-draft rule.
# v1 reads first. Per instrument: anchors, then its control (a miss voids that instrument's read, status 3, and no SignAvatars form follows on it), then the SignAvatars forms, merge and check.
# A void v1 stops the job (status 3): v1's category decides, so nothing follows. A void or failed parent or mirror is recorded and the job goes on: v1's verdict is still made, the other instrument is
# reported void (or failed), and the job ends with status 3 (void) or 1 (failed) after uploading, so the operator sees it.
# SignAvatars and SMPL-X are licensed: they are fetched to $W/sa on this pod's disk, converted there, and never uploaded (`upload` takes only $W/out). The pod is deleted after the job.
# Outputs are write-once under $D; a failure uploads the work so far to $D/partial/<UTC>/. Ends with W3-READ-DONE <status> (0 done, 1 failed, 2 the smoke stopped the job, 3 a read is void: do not retry).
[ -f "${R2ENV:-/root/r2env.sh}" ] && source "${R2ENV:-/root/r2env.sh}"
export PATH=${VENV_BIN:-/root/venv/bin}:$PATH
THREADS=${THREADS:-8}
export OMP_NUM_THREADS=$THREADS MKL_NUM_THREADS=$THREADS
cd "${ST_REPO:-/root/work/Sign-Translator}" || { echo "W3-READ-DONE 1"; exit 1; }
set -uo pipefail
O=acquisition/2026-10-17-v1/youtube-asl-v1
D=$O/round20/w3-read
TS=$(date -u +%Y%m%dT%H%M%SZ)
W=${WORK:-/root/w3-read}
DEV=${DEVICE:-cuda}
T=scripts/w3_read.py
EXPECT_GPU=${EXPECT_GPU:-NVIDIA L40S}
INSTRUMENTS=${INSTRUMENTS:-v1 parent mirror}
[ "${INSTRUMENTS%% *}" = v1 ] || { echo "ALERT v1 must read first"; echo "W3-READ-DONE 1"; exit 1; }
WRIST=${WRIST:-0}
BUDGET_SECONDS=${BUDGET_SECONDS:-10800}
STEP_TIMEOUT=${STEP_TIMEOUT:-1800}
READ_TIMEOUT=${READ_TIMEOUT:-3600}
MIN_FREE_GB=${MIN_FREE_GB:-20}
LOG=$W/w3_read.log
STARTED=$(date +%s)
COMMON="--device $DEV --threads $THREADS --instrument-cache $W/instrument --nll-group 4"
WRIST_FLAG=""
[ "$WRIST" = 1 ] && WRIST_FLAG="--wrist"

step() {
  "$@" 2>&1 | tee -a "$LOG"
  local codes=("${PIPESTATUS[@]}")
  [ "${codes[0]}" = 0 ] || return "${codes[0]}"
  [ "${codes[1]}" = 0 ] || { echo "ALERT the log could not be written (tee ${codes[1]})"; return 1; }
  return 0
}
alert() { step echo "ALERT $*" || true; }
run() { step timeout -k 60 "$STEP_TIMEOUT" python $T "$@"; }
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
    timeout -k 60 "$STEP_TIMEOUT" python $T upload --partial --out-dir "$W/out" --prefix "$D/partial/$TS" || alert "partial upload failed"
  fi
  rm -rf "$W/sa" "$W/smoke-sa"          # licensed inputs and converted states never leave this disk
  timeout -k 60 "$STEP_TIMEOUT" python $T upload-log --file "$LOG" --key "$D/logs/$TS.log" || echo "ALERT log upload failed"
  echo "W3-READ-DONE $status"
  exit "$status"
}
trap finish EXIT
trap 'exit 143' TERM INT HUP
done_() { exit "$1"; }

# one instrument: anchors, control (status 3 voids it), the SignAvatars forms, merge, check
instrument() {
  local name=$1 dir=$2 sa=$3 smoke=$4 report=$5
  guard || return 1
  run_read --instrument "$name" --forms anchors --out-dir "$dir" --resume $smoke $COMMON || { alert "$name: anchors failed"; return 1; }
  run control --instrument "$name" --out-dir "$dir" --void-prefix "$D/void"
  local control=$?
  [ "$control" != 3 ] || { alert "$name: the control failed: its read is void, do not retry"; return 3; }
  [ "$control" = 0 ] || { alert "$name: the control did not run"; return 1; }
  guard || return 1
  run_read --instrument "$name" --forms signavatars --sa-dir "$sa" --out-dir "$dir" --resume $WRIST_FLAG $smoke $COMMON || { alert "$name: the SignAvatars forms failed"; return 1; }
  run merge --instrument "$name" --out-dir "$dir" --output-file "$report" || { alert "$name: merge failed"; return 1; }
  run check --report "$report" || { alert "$name: check failed: its report stands, read it as broken"; return 1; }
  return 0
}

mkdir -p "$W/out" "$W/instrument" || done_ 1
guard || done_ 1
timeout -k 60 "$STEP_TIMEOUT" uv pip install -q 'transformers==4.57.6' sentencepiece || { alert "transformers install failed"; done_ 1; }   # the version of the stored D20 reads
run inputs --expect-gpu "${EXPECT_GPU// /_}" || { alert "the GPU or the pins do not hold"; done_ 1; }

# ---- smoke: c02 train clips through every step and instrument; D20 is not opened -------------------------------------------------
S=$W/out/smoke-$TS
run convert --sa-dir "$W/smoke-sa" --smoke-train 5 $WRIST_FLAG || { alert "smoke conversion failed"; done_ 2; }
reports=()
for name in $INSTRUMENTS; do
  instrument "$name" "$S/$name" "$W/smoke-sa" "--smoke-train 5" "$S/report-$name.json" || { alert "smoke of $name failed"; done_ 2; }
  reports+=("$S/report-$name.json")
done
run verdict --reports "${reports[@]}" --output-file "$S/verdict.json" || { alert "smoke verdict failed"; done_ 2; }
run upload --out-dir "$S" --prefix "$D/smoke/$TS" || { alert "smoke upload failed"; done_ 2; }
if [ "${SMOKE:-0}" = 1 ]; then
  step echo "SMOKE done"
  done_ 0
fi

# ---- the read: D20, only under the declared rule ----------------------------------------------------------------------------------
[ -n "${W3_DECLARED:-}" ] || { alert "W3_DECLARED is not set: no full read without the declared rule's SHA-256"; done_ 1; }
run preflight --final-key "$D/verdict.json" --void-prefix "$D/void" --declared-sha "$W3_DECLARED" || { alert "preflight refused"; done_ 1; }
R=$W/out/d20
guard || done_ 1
run convert --sa-dir "$W/sa" $WRIST_FLAG || { alert "conversion failed"; done_ 1; }
run conversion-summary --sa-dir "$W/sa" --output-file "$R/conversion.json" || { alert "conversion summary failed"; done_ 1; }      # hashes and counts only
reports=()
voids=()
fails=()
for name in $INSTRUMENTS; do
  instrument "$name" "$R/$name" "$W/sa" "" "$R/report-$name.json"
  status=$?
  if [ "$status" = 0 ]; then
    reports+=("$R/report-$name.json")
  elif [ "$name" = v1 ]; then
    alert "v1's read did not finish (status $status): v1 decides, so nothing follows"
    done_ "$status"
  elif [ "$status" = 3 ]; then
    alert "$name's read is void: reported void, v1's verdict stands"
    voids+=("$name")
  else
    alert "$name's read failed (status $status): reported failed, v1's verdict stands"
    fails+=("$name")
  fi
done
run verdict --reports "${reports[@]}" --void ${voids[@]+"${voids[@]}"} --failed ${fails[@]+"${fails[@]}"} --output-file "$R/verdict.json" || { alert "verdict failed"; done_ 1; }
run upload --out-dir "$R" --prefix "$D" || { alert "upload failed"; done_ 1; }
step echo "spent $(( $(date +%s) - STARTED )) s of $BUDGET_SECONDS"
[ "${#voids[@]}" = 0 ] || done_ 3
[ "${#fails[@]}" = 0 ] || done_ 1
done_ 0
