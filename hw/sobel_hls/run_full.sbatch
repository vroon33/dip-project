#!/bin/bash
#SBATCH --partition=debug
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=02:00:00
#SBATCH --output=%x-%j.out
# csim + csynth + cosim (RTL simulation). No Vivado implementation.
source "${VITIS_SETTINGS:?set VITIS_SETTINGS to the settings64.sh of Vitis 2025.1}"
export LM_LICENSE_FILE="${LM_LICENSE_FILE:?set LM_LICENSE_FILE to your AMD licence server}"
ROOT="${SLURM_SUBMIT_DIR:-$(pwd)}"   # submit from the sobel_hls folder
hostname; date
for cfg in "$@"; do
  cd "$ROOT/builds/$cfg" || exit 1
  vitis-run --mode hls --csim --config hls_config.cfg --work_dir comp > csim.log 2>&1; echo "$cfg csim exit=$?"
  v++ -c --mode hls --config hls_config.cfg --work_dir comp > csynth.log 2>&1; echo "$cfg csynth exit=$?"
  vitis-run --mode hls --cosim --config hls_config.cfg --work_dir comp > cosim.log 2>&1; echo "$cfg cosim exit=$?"
done
date
