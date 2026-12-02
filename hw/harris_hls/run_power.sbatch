#!/bin/bash
#SBATCH --job-name=dip-hpower
#SBATCH --partition=debug
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=04:00:00
#SBATCH --output=%x-%j.out
# Power of the 10 ns post-route designs with switching activity from a post-route functional
# simulation of the netlist on the cosim stimulus (all 8 golden vector sets).
# For each config: netlist (funcsim) -> xsim with the HLS cosim testbench -> SAIF -> report_power.
# Checks that the netlist simulation writes the same outputs as the RTL cosim.
# Usage (from harris_hls): sbatch run_power.sbatch <config>...
# Derived from ../sobel_hls/run_power.sbatch (names substituted); deletes the simulation copy and
# SAIF after a successful run to save disk space (reports are kept).
source "${VITIS_SETTINGS:?set VITIS_SETTINGS to the settings64.sh of Vitis 2025.1}"
export LM_LICENSE_FILE="${LM_LICENSE_FILE:?set LM_LICENSE_FILE to your AMD licence server}"
ROOT="${SLURM_SUBMIT_DIR:-$(pwd)}"; F="$ROOT/power_flow"
hostname; date
for cfg in "$@"; do
  t0=$(date +%s)
  C="$ROOT/builds/$cfg/comp/hls"; P="$ROOT/builds/$cfg/power"
  DCP="$C/impl/verilog/project.runs/impl_1/bd_0_wrapper_routed.dcp"
  [ -f "$DCP" ] || { echo "$cfg: no routed dcp"; continue; }
  rm -rf "$P"; mkdir -p "$P/sim/tv"
  rsync -a --exclude xsim.dir --exclude '*.wdb' --exclude '*.log' --exclude '*.csv' "$C/sim/verilog/" "$P/sim/verilog/"
  cp -r "$C/sim/tv/cdatafile" "$C/sim/tv/stream_size" "$P/sim/tv/"; mkdir -p "$P/sim/tv/rtldatafile"
  cd "$P"
  vivado -mode batch -nojournal -log netlist.log -source "$F/netlist.tcl" -tclargs "$DCP" "$P/sim/verilog/netlist.v" "$P/vectorless_power.rpt" > /dev/null 2>&1
  grep "^TOP" netlist.log
  [ -s "$P/sim/verilog/netlist.v" ] || { echo "$cfg: FAILED netlist step (see $P/netlist.log)"; continue; }
  cd "$P/sim/verilog"
  # simulate the HLS module itself (its ports match the cosim testbench)
  # simulate the IP-level module bd_0_hls_inst_0 (ports match the cosim testbench; it also holds the
  # constant drivers that Vivado moved out of the HLS module, e.g. output bits proven to be 0)
  sed -i -E 's/\bbd_0_hls_inst_0\b/harris_hls/g' netlist.v
  [ "$(grep -c '^module harris_hls$' netlist.v)" = 1 ] || echo "$cfg: module rename failed"
  cp "$F/dataflow_monitor_stub.sv" dataflow_monitor.sv
  { echo 'sv xil_defaultlib "glbl.v"'; echo 'sv xil_defaultlib "netlist.v"';
    grep -v -E '"(glbl|harris_hls[^"]*)\.v"' harris_hls.prj | grep -v '^\s*$'; } > power.prj
  grep -q autotb power.prj || echo 'sv xil_defaultlib "harris_hls.autotb.v"' >> power.prj
  xelab xil_defaultlib.apatb_harris_hls_top xil_defaultlib.glbl -prj power.prj -L unisims_ver -L xpm -L uvm \
    -relax -i ./svr -i ./svtb -i ./file_agent -i ./harris_hls_subsystem -debug all -s pwr > xelab_pwr.log 2>&1; e1=$?
  xsim pwr -testplusarg "UVM_VERBOSITY=UVM_NONE" -testplusarg "UVM_TESTNAME=harris_hls_test_lib" \
    -testplusarg "UVM_TIMEOUT=20000000000000" --noieeewarnings -tclbatch "$F/saif.tcl" > xsim_pwr.log 2>&1; e2=$?
  same=1
  for o in r_out f_out; do
    cmp -s "$C/sim/tv/rtldatafile/rtl.harris_hls.autotvout_$o.dat" "$P/sim/tv/rtldatafile/rtl.harris_hls.autotvout_$o.dat" || same=0
  done
  if [ "$e1" != 0 ] || [ "$e2" != 0 ] || [ "$same" != 1 ]; then
    echo "$cfg: FAILED simulation (xelab=$e1 xsim=$e2 outputs_equal_rtl_cosim=$same); no power computed"; continue
  fi
  cd "$P"
  python3 "$F/nest_saif.py" sim/verilog/activity.saif activity_nested.saif
  vivado -mode batch -nojournal -log power.log -source "$F/power.tcl" -tclargs "$DCP" "$P/activity_nested.saif" "$P/saif_power.rpt" > /dev/null 2>&1; e3=$?
  tot=$(grep -E '^\| Total On-Chip Power' saif_power.rpt | head -1); dyn=$(grep -E '^\| Dynamic \(W\)' saif_power.rpt | head -1)
  conf=$(grep -E '^\| Confidence Level' saif_power.rpt | head -1)
  echo "$cfg xelab=$e1 xsim=$e2 vivado=$e3 outputs_equal_rtl_cosim=$same $tot $dyn $conf $(( $(date +%s) - t0 )) s"
  [ -f "$P/saif_power.xpe" ] && rm -rf "$P/sim" "$P/activity_nested.saif"
done
date
