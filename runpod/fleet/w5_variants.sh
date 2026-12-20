#!/usr/bin/env bash
# w5_variants.sh — W5 phase 2 on D20: the official composition form and three motion variants at predicted timing over 24 fresh
# word draws (9 to 32), read by instrument v1 (BLEU, likelihood) and recogniser v2 (spotting guard), then the declared verdict
# (reports/w5_variant_rule.md, scripts/w5_variant_verdict.py). Evaluation only: NOTHING TRAINS. DECLARED 2026-12-20 15:03 UTC.
#
#   W5_PHASE=draws W5_POD=<0..3> [SMOKE=1] bash runpod/fleet/w5_variants.sh     (GPU, one L40S per pod)
#   W5_PHASE=verdict bash runpod/fleet/w5_variants.sh                           (CPU, after all four pods)
#
# A full run refuses until W5_DECLARED below holds the plan commit that declares the stamped rule (a reviewed change of this file).
# Pod p runs draws p+9, p+13, p+17, p+21, p+25, p+29, in that order, after its reproduction check. W5_ATTEMPT (1-5, default 1)
# names the attempt, as A5's: a draw final under any attempt (all four merged arms stored) is skipped; otherwise its cache and
# arms are made under draw{K}-cache/attempt{A} and draw{K}-attempt{A}-*, with the draw's own seeds (a new attempt after a
# device mismatch redraws the same samples on the right device; a draw's seeds are never replaced):
#   check    per pod and attempt: the official arm (a10's own list, --core-margin 0.1) on the STORED cache, first 500 clips on
#            pod 0 and first 32 on pods 1-3, against the stored a10 shard (round20_compare same-codes --whole-read), then
#            scripts/w5_pod_check.py: real, blank and blank@predicted hypotheses identical on every checked clip and their
#            likelihoods exactly equal. Motion, plans or any of those differ -> ALERT, the pod runs nothing else. Only main-form
#            hypotheses differ (exit 3) -> ALERT logged and the pod goes on. When the check is stored, a 32-clip recheck under a
#            stamped key runs first, so a resumed or replacement pod is checked before any draw. The stored draw counts in no mean.
#   per draw K: the cache (round20_word_cache.py --draw K, gains on, 16 samples, choices 4,8,16 by v3d, 4 shard processes on the
#            GPU; the first failed shard stops the others at once), then official, v1 (--core-margin 0), v2 (+ --core-squeeze-cap 1.5), v3 (+ --core-squeeze-cap 1.25), each a
#            single-shard round15_compose_eval run on that draw's cache and a --report-only merge.
# Resumable and write-once: every R2 key is tested before it is made and never overwritten; a stored cache shard, index, arm
# shard or merged report is reused, the rest is made. A draw's arms never run before its cache index is stored.
# SMOKE=1 (W5_PHASE=draws, W5_POD=0 only): draw 9 on the first 5 D20 clips with a 4-sample cache (choices 1,4), the arms at best
# of 4, the check on 32 clips (one whole translator batch), keys under $OUT/smoke/<UTC stamp>/; no verdict, nothing decides on it.
# Every step runs under a timeout (coreutils timeout; a step past it fails the job: check run 2 h, cache shard 8 h, arm run 2 h,
# merges and checks 30 min, verdict 2 h), and each draw starts only with at least W5_MIN_FREE_GB (default 20) GB free on the
# working and temporary disks. A void verdict prints ALERT and the job fails, now and on any rerun that finds it stored.
# D20 only: nothing here reads C20, the reserve or How2Sign test. Ends with one line: W5-VARIANTS-DONE <0|1>.
set -uo pipefail
W5_DECLARED="49ce09bc9dcf55d401dce8c384fbf33d0b816a9b"        # the plan commit of the stamped declaration; empty: a full run refuses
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
command -v timeout >/dev/null || die "no timeout command on this pod"
step() { local limit=$1; shift; timeout --kill-after=60 "$limit" "$@"; }     # step LIMIT COMMAND...: one bounded step
free_gb() { df -Pk "$1" | awk 'NR == 2 { print int($4 / 1048576) }'; }
disk_ok() {   # disk_ok WHAT: stop unless the working and temporary disks each hold W5_MIN_FREE_GB
  local need=${W5_MIN_FREE_GB:-20} d gb
  for d in "$PWD" "${TMPDIR:-/tmp}"; do
    gb=$(free_gb "$d"); [ -n "$gb" ] && [ "$gb" -ge "$need" ] || die "$1: $d has ${gb:-unknown} GB free, under $need GB"
  done
}
void_stop() {   # void_stop KEY: a stored verdict that is void, or that cannot be read, fails the job
  python -c "import os,sys,json; from signtranslator.data.text_motion_dataset import R2Store; sys.exit(3 if json.loads(R2Store(os.environ).get(sys.argv[1])).get('void') else 0)" "$1"
  local rc=$?
  [ $rc = 3 ] && die "w5 verdict VOID (stored at $1)"
  [ $rc = 0 ] || die "w5 verdict at $1 could not be read (exit $rc)"; return 0
}

PHASE=${W5_PHASE:-none}
case ${SMOKE:-0} in 0|1) ;; *) die "SMOKE must be 0 or 1" ;; esac
[ -z "${SET:-}" ] || [ "$SET" = d20 ] || die "SET: this read is D20 only"
case $PHASE in
  draws) case ${W5_POD:-} in 0|1|2|3) ;; *) die "W5_POD must be 0, 1, 2 or 3" ;; esac ;;
  verdict) [ -z "${W5_POD:-}" ] || die "the verdict reads all four pods' draws: no W5_POD"; [ "${SMOKE:-0}" = 0 ] || die "a smoke has no verdict" ;;
  *) die "W5_PHASE must be draws or verdict" ;;
esac
[ "${SMOKE:-0}" = 1 ] || [ -n "$W5_DECLARED" ] || die "a full run needs W5_DECLARED in this file: the rule is a draft"
[ "${SMOKE:-0}" = 0 ] || [ "${W5_POD:-}" = 0 ] || die "a smoke runs on pod 0 only"

O=acquisition/2026-10-17-v1/youtube-asl-v1
A=$O/round20/phase-a
OUT=$O/round20/w5-variants
R10=$O/round10-mixed-v1/manifest.json; R10SHA=ccfd10b8961e95523ac7938c84261c89f22c8ae786af961908fbeba21fa5647a
R14BSHA=710a3941dce4abf099a336705203a719f441c8cac5847b0e59ed7679d515eb7d     # the generator's mix (W14b)
D20=$O/round20/d20.json; D20SHA=d311703b748821822f65f8e65c5e6bd81422d5e16231171f0ab1ea54e185dabe
MODEL=42389ca48d48ac9923843557d66cd3e98c0faf0d5df54a3d5752ddb41f4e6f21      # the declared stage-2 model
W14B=training-runs/tokens-rvq-d0b-prior-r14b-w14b/checkpoints/step-00030000.pt
W14BSHA=0a689471fc6ea90277ba29fd96650119e404da6ccc63907978b9e3edaa71e563
IDX=$A/cache-w14b-r10/index.json; IDXSHA=d316d544b3a76099e6b5960a8c521ec57aa232f583379b09043b8ec17fc9756a
STORED=$A/a10-predicted-gains-r10-shard0.json; STOREDSHA=659b4f0050e19c0e27e5f924dc56f172ffe9d726330fc1246ebbe886b56cbc49
BT=training-runs/back-translator-kp2d-uwb-ft-v1; BTSHA=3db49bb084ed499bceffbbd93b83d6f62059da0d6727369c9472b029668b0dba
BTCK=$BT/checkpoints/step-00009000.pt; BTCKSHA=2e3ded3fa5524371bdf0986c515ebdfffadb8040cb6cf94a67881c4a4326f5d8
V2=training-runs/sign-recognizer-v2; V2SHA=8989a03b8af3137659f375f1f7c64507a7341061e77b19a5f677cfa230661497
V2CK=$V2/checkpoints/step-00027000.pt; V2CKSHA=a126bf42c0fa4ce8a00e168efbe785668a9ee98600d1146e0d0503c087ba82fb
V3D=training-runs/sign-recognizer-v3d; V3DSHA=3b50a8168e9365984a1f5eb42dd1525466e700bae4036c9bb485a23704cd7ba0
V3DCK=$V3D/checkpoints/step-00012000.pt; V3DCKSHA=0c6c10e232037e869f3983ed6df16df44b3e0a092cbfa34d40ca744cbf00a4e2

if [ "$PHASE" = verdict ]; then
  V=$OUT/w5-verdict.json
  if exists $V; then echo "stored: $V"; void_stop $V
  else
    step 2h python scripts/w5_variant_verdict.py --prefix $OUT --draws 9-32 --declared "$W5_DECLARED" --output-key $V \
      || die "verdict: void or failed (a void verdict is stored; see its void_reasons)"
    echo "W5 verdict $V $(sha $V)"
  fi
  done_line 0; exit 0
fi

DEV=cpu; command -v nvidia-smi >/dev/null && nvidia-smi -L >/dev/null 2>&1 && DEV=cuda
[ "$DEV" = cuda ] || [ "${SMOKE:-0}" = 1 ] || die "a full run needs a GPU, as the stored a10 read (DEV=$DEV)"
echo "W5 pod $W5_POD device $DEV $( [ "$DEV" = cuda ] && nvidia-smi -L 2>&1 | head -1), transformers $(python -c 'import transformers; print(transformers.__version__)')"
for p in "$R10 $R10SHA" "$D20 $D20SHA" "$W14B $W14BSHA" "$IDX $IDXSHA" "$STORED $STOREDSHA" "$BT/best.json $BTSHA" "$BTCK $BTCKSHA" \
         "$V2/best.json $V2SHA" "$V2CK $V2CKSHA" "$V3D/best.json $V3DSHA" "$V3DCK $V3DCKSHA"; do
  set -- $p; pin "$1" "$2"
done
POD=$W5_POD; LOGS=${W5_LOGS:-/root}; ATTEMPT=${W5_ATTEMPT:-1}
case $ATTEMPT in 1|2|3|4|5) ;; *) die "W5_ATTEMPT must be 1 to 5" ;; esac
CLIPS=500; SAMPLES=16; CHOOSE=4,8,16; N=16
DRAWS="$(( POD + 9 )) $(( POD + 13 )) $(( POD + 17 )) $(( POD + 21 )) $(( POD + 25 )) $(( POD + 29 ))"
# checks read whole translator batches (32 clips, the block of every stored read): a shorter run is another batch shape and
# can move a likelihood by 1e-5 on the same pod (the stored 5-clip smokes of a10 and a0 each differ on one clip's blank)
RECHECK=32
CHECKCLIPS=32; [ "$POD" = 0 ] && CHECKCLIPS=500
if [ "${SMOKE:-0}" = 1 ]; then
  OUT=$OUT/smoke/$(date -u +%Y%m%dT%H%M%SZ); CLIPS=5; SAMPLES=4; CHOOSE=1,4; N=4; DRAWS=9; CHECKCLIPS=32
fi
# a10's list (runpod/fleet/round20_phase_a.sh, phase a10, ARM=gains) without its cache, best-of and margin; each run gives them
BASE="--mix-key $R10 --mix-sha256 $R10SHA --sentences-key $D20 --sentences-sha256 $D20SHA \
  --selection stage1 --timing sign-fitted --expect-model-sha256 $MODEL --likelihood --device $DEV \
  --variants core_crossfade --recognizer-run sign-recognizer-v2 --predicted-duration --expect-duration-model=-0.083,0.3691,18289 \
  --wrist-span-read"

# the reproduction check, per pod and attempt: the official arm on the stored cache against the stored a10 shard, then the
# environment check (real, blank and blank@predicted hypotheses and likelihoods exactly as stored). Write-once; when stored,
# a 32-clip recheck (one whole translator batch) under a stamped key still runs first, so a resumed or replacement pod is
# checked before any draw.
pod_check() {   # pod_check TAG CLIPS: one check; stops the pod on any difference
  local tag=$1 clips=$2 part=$OUT/pod$POD-attempt$ATTEMPT-$1-shard0.json compare=$OUT/pod$POD-attempt$ATTEMPT-$1-reproduces.json
  local envkey=$OUT/pod$POD-attempt$ATTEMPT-$1-environment.json
  disk_ok "pod $POD $tag"
  exists $part || step 2h python scripts/round15_compose_eval.py run $BASE --clips $clips --word-cache-key $IDX \
    --word-cache-sha256 $IDXSHA --word-cache-n 16 --core-margin 0.1 --output-key $part || die "run pod $POD $tag"
  if ! exists $compare; then
    step 30m python scripts/round20_compare.py same-codes --whole-read --a $part --b $STORED --form core_crossfade --first $clips \
      --output-key $compare
    case $? in
      0) ;;
      3) echo "ALERT w5 pod $POD $tag: official main-form hypotheses differ from the stored a10 with equal motion (counts in $compare)" ;;
      *) die "w5 pod $POD $tag: the official arm does not reproduce the stored a10 read; this pod runs nothing else" ;;
    esac
  fi
  exists $envkey || step 30m python scripts/w5_pod_check.py --run $part --stored $STORED --compare $compare --clips $clips \
    --output-key $envkey || die "w5 pod $POD $tag: another environment than the stored a10 read; this pod runs nothing else"
}
CHECKTAG=check
if exists $OUT/pod$POD-attempt$ATTEMPT-check-environment.json; then
  echo "stored: pod $POD attempt $ATTEMPT check; rechecking this pod on its first $RECHECK clips"
  pod_check recheck-$(date -u +%Y%m%dT%H%M%SZ) $RECHECK
else
  pod_check check $CHECKCLIPS
fi

ARMS="official v1 v2 v3"
final_attempt() {   # final_attempt K: the attempt (1-5) holding all four of draw K's merged arms, or nothing
  local k=$1 a arm all
  for a in 1 2 3 4 5; do
    all=1
    for arm in $ARMS; do exists $OUT/draw$k-attempt$a-$arm-r10.json || { all=0; break; }; done
    [ $all = 1 ] && { echo $a; return 0; }
  done
  return 0
}

CACHED=" "            # draws whose cache index of this attempt is stored (found stored, or merged by this run)
cache() {   # cache K: draw K's best-of-16 cache under this attempt, write-once and resumable per shard; same seeds in every attempt
  local k=$1 prefix=$OUT/draw$1-cache/attempt$ATTEMPT pids=() failed=0 running q ended=" "
  if exists $prefix/index.json; then echo "stored: $prefix/index.json"; CACHED="$CACHED$k "; return 0; fi
  for s in 0 1 2 3; do
    exists $prefix/shard-$s-of-4.json && continue
    OMP_NUM_THREADS=$(( T / 4 > 0 ? T / 4 : 1 )) timeout --kill-after=60 8h python scripts/round20_word_cache.py run --prefix $prefix \
      --mix-key $R10 --mix-sha256 $R10SHA --sentences-key $D20 --sentences-sha256 $D20SHA --clips $CLIPS \
      --checkpoint-key $W14B --generator-mix-sha256 $R14BSHA --samples $SAMPLES --choose $CHOOSE \
      --recognizer-run sign-recognizer-v3d --device $DEV --shards 4 --shard $s --draw $k \
      --comp-a-job-file runpod/fleet/w5_variants.sh > $LOGS/w5-cache-$k-$s.log 2>&1 & pids+=($!)
  done
  while :; do   # poll every shard: the first failure stops the others at once
    running=0
    for q in "${pids[@]:-}"; do
      [ -n "$q" ] || continue
      case "$ended" in *" $q "*) continue ;; esac
      if kill -0 $q 2>/dev/null; then running=1; continue; fi
      wait $q || failed=1; ended="$ended$q "
    done
    if [ $failed = 1 ]; then for q in "${pids[@]:-}"; do [ -n "$q" ] && kill $q 2>/dev/null; done; break; fi
    [ $running = 0 ] && break
    sleep 10
  done
  wait
  [ $failed = 0 ] || die "draw $k: a cache shard failed, the others were stopped (logs $LOGS/w5-cache-$k-*.log); stored shards are kept"
  step 30m python scripts/round20_word_cache.py merge --prefix $prefix --shards 4 || die "draw $k: cache merge"
  CACHED="$CACHED$k "
  echo "W5 draw $k attempt $ATTEMPT cache $prefix/index.json $(sha $prefix/index.json)"
}

arm() {   # arm K NAME OPTIONS...: one write-once run on draw K's cache of this attempt and its report-only merge
  local k=$1 name=$2; shift 2
  local part=$OUT/draw$k-attempt$ATTEMPT-$name-r10-shard0.json merged=$OUT/draw$k-attempt$ATTEMPT-$name-r10.json
  local idx=$OUT/draw$k-cache/attempt$ATTEMPT/index.json
  if exists $merged; then echo "stored: $merged (not rerun)"; return 0; fi
  case "$CACHED" in *" $k "*) ;; *) die "draw $k $name: the draw's cache is not stored" ;; esac
  local idxsha; idxsha=$(sha $idx); [ -n "$idxsha" ] || die "draw $k: no hash of $idx"
  exists $part || step 2h python scripts/round15_compose_eval.py run $BASE --clips $CLIPS --word-cache-key $idx \
    --word-cache-sha256 $idxsha --word-cache-n $N "$@" --output-key $part || die "run draw $k $name"
  step 30m python scripts/round15_compose_eval.py merge --report-only --shard-keys $part --output-key $merged || die "merge draw $k $name"
  local hash; hash=$(sha $merged); [ -n "$hash" ] || die "w5: no hash of $merged"
  echo "W5 draw $k attempt $ATTEMPT $name $merged $hash"
}

for K in $DRAWS; do
  F=$(final_attempt $K)
  if [ -n "$F" ]; then echo "W5 pod $POD draw $K final under attempt $F (not rerun)"; continue; fi
  disk_ok "draw $K"
  cache $K
  arm $K official --core-margin 0.1
  arm $K v1 --core-margin 0
  arm $K v2 --core-margin 0 --core-squeeze-cap 1.5
  arm $K v3 --core-margin 0 --core-squeeze-cap 1.25
  echo "W5 pod $POD draw $K done (attempt $ATTEMPT)"
done
done_line 0
