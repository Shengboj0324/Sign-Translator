#!/bin/bash
source /private/tmp/claude-501/s/211360666117/scratchpad/w2b/scripts/env.sh
cd /private/tmp/claude-501/s/211360666117/scratchpad/w2b
export W2B_TAG=dose W2B_FORMS='{"b2": [2.0, 4], "b3": [3.0, 4], "b4": [4.0, 4], "b6": [6.0, 4], "w25": [2.5, 1], "w35": [3.5, 1]}'
nice -n 10 $PY scripts/v1local.py $1 $2 > logs/v1dose_$1.log 2>&1
