#!/bin/bash
source /private/tmp/claude-501/s/211360666117/scratchpad/w2b/scripts/env.sh
cd /private/tmp/claude-501/s/211360666117/scratchpad/w2b
nice -n 10 $PY scripts/gen_rebuild.py --start $1 --clips $2 > logs/gen_$1.log 2>&1
