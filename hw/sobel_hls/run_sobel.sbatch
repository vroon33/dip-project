#!/bin/bash
#SBATCH --job-name=dip-sobel-hls
#SBATCH --partition=debug
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=01:30:00
#SBATCH --output=%x-%j.out
# csim + csynth only (no cosim, no Vivado implementation).
source "${VITIS_SETTINGS:?set VITIS_SETTINGS to the settings64.sh of Vitis 2025.1}"
export LM_LICENSE_FILE="${LM_LICENSE_FILE:?set LM_LICENSE_FILE to your AMD licence server}"
ROOT="${SLURM_SUBMIT_DIR:-$(pwd)}"   # submit from the sobel_hls folder
hostname; date
for cfg in "$@"; do
  cd "$ROOT/builds/$cfg" || exit 1
  echo "=== $cfg CSIM ==="
  vitis-run --mode hls --csim --config hls_config.cfg --work_dir comp > csim.log 2>&1
  echo "$cfg csim exit=$?"; grep -E 'PASS|FAIL|MISMATCH|ERROR' csim.log | grep -v '^INFO' | head -20
  echo "=== $cfg CSYNTH ==="
  v++ -c --mode hls --config hls_config.cfg --work_dir comp > csynth.log 2>&1
  echo "$cfg csynth exit=$?"; grep -E 'Final II|Estimated Fmax|WARNING|CRITICAL|ERROR' csynth.log | head -20
done
date
