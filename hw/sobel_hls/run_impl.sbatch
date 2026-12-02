#!/bin/bash
#SBATCH --job-name=dip-sobel-impl
#SBATCH --partition=debug
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=02:00:00
#SBATCH --output=%x-%j.out
# Vivado out-of-context synthesis + place and route of already-csynthesised builds.
# Defaults from hls_ide_config_data.json: hls.vivado.flow=impl, rtl=verilog, clock = HLS clock (10 ns).
source "${VITIS_SETTINGS:?set VITIS_SETTINGS to the settings64.sh of Vitis 2025.1}"
export LM_LICENSE_FILE="${LM_LICENSE_FILE:?set LM_LICENSE_FILE to your AMD licence server}"
ROOT="${SLURM_SUBMIT_DIR:-$(pwd)}"   # submit from the sobel_hls folder
hostname; date
for cfg in "$@"; do
  cd "$ROOT/builds/$cfg" || exit 1
  echo "=== $cfg IMPL ==="; t0=$(date +%s)
  vitis-run --mode hls --impl --config hls_config.cfg --work_dir comp > impl.log 2>&1
  echo "$cfg impl exit=$? ($(( $(date +%s) - t0 )) s)"
  grep -E 'CRITICAL|ERROR|Timing|WNS|met|LUT|FF|DSP|BRAM' impl.log | grep -v '^INFO: \[Common' | tail -30
done
date
