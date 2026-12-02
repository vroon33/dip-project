#!/bin/bash
#SBATCH --job-name=dip-ctrlchk
#SBATCH --partition=debug
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=8G
#SBATCH --time=02:00:00
#SBATCH --output=%x-%j.out
# Exhaustive header check of the control-operator circuits (ctrl_check.py), then the regression
# tests of py/ that depend on eal.py. Submit from hw/evoapprox_characterize.
cd "${SLURM_SUBMIT_DIR:-$(pwd)}"
PY="${PY:-$HOME/miniconda3/envs/dip/bin/python}"
export EVOAPPROXLIB="${EVOAPPROXLIB:-$HOME/DIP_M26/deps/evoapproxlib}"
hostname; date
"$PY" ctrl_check.py ctrl_params.csv ctrl_check_build 8 > ../../logs/ctrl_check.log 2>&1; echo "ctrl_check exit $?"
tail -6 ../../logs/ctrl_check.log
cd ../../py
for t in test_eal test_arith_ref test_harris; do
  "$PY" $t.py > ../logs/${t}_after_ctrl.log 2>&1; echo "$t exit $?"; grep "TOTAL FAILURES" ../logs/${t}_after_ctrl.log
done
date
