#!/bin/bash
source /private/tmp/claude-501/s/211360666117/scratchpad/w2b/scripts/env.sh
cd /private/tmp/claude-501/s/211360666117/scratchpad/w2b
ulimit -v 4194304 2>/dev/null
nice -n 10 $PY scripts/capture.py > logs/capture.log 2>&1
