#!/bin/bash
cd ~/src/Sign-Translator || exit 1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
S=/private/tmp/claude-501/s/211360666117/scratchpad/w2a/scripts; P=~/.venvs/sign-translator/bin/python
for i in 0 1 2 3 4; do nice $P -I $S/features.py $i 5 & done; wait
nice $P -I $S/offsets.py
nice $P -I $S/analyze.py &
nice $P -I $S/analyze.py --no-swap-mask &
nice $P -I $S/analyze.py --lag-source two_view &
wait
nice $P -I $S/summarise.py &
nice $P -I $S/summarise.py _noswapmask &
nice $P -I $S/summarise.py _tvlag &
wait
