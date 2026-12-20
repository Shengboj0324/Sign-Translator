#!/usr/bin/env bash
# every remaining draw x arm, at most 4 at once
set -uo pipefail
S=/private/tmp/claude-501/s/211360666117/scratchpad/phase3
jobs=""
for arm in top10 margin0; do for d in 1 2 3 4 5 6 7 8; do
  [ -f $S/out/rebuild-draw$d-$arm.json ] || jobs="$jobs $d:$arm"
done; done
echo $jobs | tr ' ' '\n' | grep . | xargs -P 4 -I{} bash -c 'x={}; bash '"$S"'/scripts/run_rebuild.sh ${x%%:*} ${x##*:} && echo done {} || echo FAILED {}'
