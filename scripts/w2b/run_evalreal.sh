#!/bin/bash
source /private/tmp/claude-501/s/211360666117/scratchpad/w2b/scripts/env.sh
cd /private/tmp/claude-501/s/211360666117/scratchpad/w2b
nice -n 10 $PY scripts/evalreal.py > logs/evalreal.log 2>&1
