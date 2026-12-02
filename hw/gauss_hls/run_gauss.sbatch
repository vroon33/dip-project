#!/bin/bash
#SBATCH --job-name=dip-gauss
#SBATCH --partition=debug
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --time=06:00:00
#SBATCH --output=%x-%j.out
# csim, csynth, cosim and Vivado OOC implementation (10 ns) of Gaussian build folders.
# Usage (from gauss_hls): sbatch run_gauss.sbatch [--csim-only] <config>...
source "${VITIS_SETTINGS:?set VITIS_SETTINGS to the settings64.sh of Vitis 2025.1}"
export LM_LICENSE_FILE="${LM_LICENSE_FILE:?set LM_LICENSE_FILE to your AMD licence server}"
ROOT="${SLURM_SUBMIT_DIR:-$(pwd)}"
BDIR="${BDIR:-builds}"   # builds or builds_fabric (every multiplier in fabric)
ONLY=0; [ "$1" = "--csim-only" ] && { ONLY=1; shift; }
hostname; date
for cfg in "$@"; do
  cd "$ROOT/$BDIR/$cfg" || { echo "$cfg: no build folder"; continue; }
  t0=$(date +%s)
  vitis-run --mode hls --csim --config hls_config.cfg --work_dir comp > csim.log 2>&1; e1=$?
  cs=$(grep -c ": PASS (0 mismatches" csim.log)
  if [ $ONLY = 1 ]; then echo "$cfg csim=$e1 pass=$cs/8"; grep -E "FAIL|mismatch" csim.log | head -5; continue; fi
  v++ -c --mode hls --config hls_config.cfg --work_dir comp > csynth.log 2>&1; e2=$?
  vitis-run --mode hls --cosim --config hls_config.cfg --work_dir comp > cosim.log 2>&1; e3=$?
  vitis-run --mode hls --impl --config hls_config.cfg --work_dir comp > impl.log 2>&1; e4=$?
  rm -rf impl_report_10ns; cp -r comp/hls/impl/report/verilog impl_report_10ns 2>/dev/null
  co=$(grep -o -E '\| *(Pass|Fail)' comp/hls/sim/report/gauss_hls_cosim.rpt 2>/dev/null | head -1)
  ii=$(grep -h -o -E 'Final II = [0-9]+, Depth = [0-9]+' csynth.log | head -1)
  echo "$cfg exits csim=$e1 csynth=$e2 cosim=$e3 impl=$e4 csim_pass=$cs/8 cosim=[$co] [$ii] $(( $(date +%s) - t0 )) s"
  # storage: keep reports only (a later power run must rerun cosim first)
  [ -d comp/hls/sim ] && find comp/hls/sim -mindepth 1 -maxdepth 1 ! -name report -exec rm -rf {} +
  rm -rf comp/hls/csim
done
date
