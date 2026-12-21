set -a; source ~/src/Sign-Translator/.env.r2.local; set +a
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 NUMEXPR_NUM_THREADS=1
PY=~/.venvs/sign-translator/bin/python
