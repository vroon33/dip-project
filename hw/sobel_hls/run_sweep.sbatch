#!/bin/bash
#SBATCH --job-name=dip-sweep
#SBATCH --partition=debug
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=12G
#SBATCH --time=04:00:00
#SBATCH --output=%x-%j.out
# Full 10 ns flow for configs whose build folders exist (made by gen/golden.py):
# csim (vs Python golden vectors), csynth, cosim (RTL vs golden), Vivado OOC implementation.
# The post-route report is copied to builds/<cfg>/impl_report_10ns (what collect_impl.py reads).
# Usage (from the sobel_hls folder): sbatch run_sweep.sbatch <config>...
source "${VITIS_SETTINGS:?set VITIS_SETTINGS to the settings64.sh of Vitis 2025.1}"
export LM_LICENSE_FILE="${LM_LICENSE_FILE:?set LM_LICENSE_FILE to your AMD licence server}"
ROOT="${SLURM_SUBMIT_DIR:-$(pwd)}"
hostname; date
for cfg in "$@"; do
  cd "$ROOT/builds/$cfg" || { echo "$cfg: no build folder"; continue; }
  t0=$(date +%s)
  vitis-run --mode hls --csim --config hls_config.cfg --work_dir comp > csim.log 2>&1; e1=$?
  v++ -c --mode hls --config hls_config.cfg --work_dir comp > csynth.log 2>&1; e2=$?
  vitis-run --mode hls --cosim --config hls_config.cfg --work_dir comp > cosim.log 2>&1; e3=$?
  vitis-run --mode hls --impl --config hls_config.cfg --work_dir comp > impl.log 2>&1; e4=$?
  rm -rf impl_report_10ns; cp -r comp/hls/impl/report/verilog impl_report_10ns
  cs=$(grep -c "PASS (0 mismatches)" csim.log); co=$(grep -o -E '\| *(Pass|Fail)' comp/hls/sim/report/sobel_hls_cosim.rpt | head -1)
  echo "$cfg exits csim=$e1 csynth=$e2 cosim=$e3 impl=$e4 csim_pass=$cs/7 cosim=[$co] $(( $(date +%s) - t0 )) s"
done
date
