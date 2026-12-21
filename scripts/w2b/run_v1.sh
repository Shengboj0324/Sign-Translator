#!/bin/bash
source /private/tmp/claude-501/s/211360666117/scratchpad/w2b/scripts/env.sh
cd /private/tmp/claude-501/s/211360666117/scratchpad/w2b
nice -n 10 $PY scripts/v1local.py $1 $2 > logs/v1_$1.log 2>&1
