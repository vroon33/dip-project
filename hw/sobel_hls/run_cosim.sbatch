#!/bin/bash
#SBATCH --job-name=dip-sobel-cosim
#SBATCH --partition=debug
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=02:00:00
#SBATCH --output=%x-%j.out
# C/RTL co-simulation only (RTL simulation with xsim). No Vivado implementation.
source "${VITIS_SETTINGS:?set VITIS_SETTINGS to the settings64.sh of Vitis 2025.1}"
export LM_LICENSE_FILE="${LM_LICENSE_FILE:?set LM_LICENSE_FILE to your AMD licence server}"
ROOT="${SLURM_SUBMIT_DIR:-$(pwd)}"   # submit from the sobel_hls folder
hostname; date
for cfg in "$@"; do
  cd "$ROOT/builds/$cfg" || exit 1
  echo "=== $cfg COSIM === $(date +%T)"
  vitis-run --mode hls --cosim --config hls_config.cfg --work_dir comp > cosim.log 2>&1
  echo "$cfg cosim exit=$? $(date +%T)"
  grep -E 'CONFIG|FAIL|MISMATCH|C/RTL co-simulation finished|\*\*\* C/RTL|ERROR|CRITICAL' cosim.log | head -20
done
date
