#!/bin/bash
#SBATCH --job-name=dip-adderchar
#SBATCH --partition=debug
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=4G
#SBATCH --time=00:45:00
#SBATCH --output=%x-%j.out
cd "${SLURM_SUBMIT_DIR:-$(pwd)}"
PY="${PY:-$HOME/miniconda3/envs/dip/bin/python}"
EVOAPPROXLIB="${EVOAPPROXLIB:-../../../deps/evoapproxlib}"
hostname; date
"$PY" gen_harness.py "$EVOAPPROXLIB" . || exit 1
gcc --version | head -1
gcc -O2 -std=c99 -w -o harness harness.c -lm || exit 1
echo "compiled"
time ./harness pairs > results.csv
echo "harness exit=$?"
wc -l results.csv
date
