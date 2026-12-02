# Post-route power with switching activity from the netlist simulation (SAIF).
# Usage: vivado -mode batch -source power.tcl -tclargs <routed.dcp> <file.saif> <out.rpt>
lassign $argv dcp saif rpt
open_checkpoint $dcp
set p [get_property PERIOD [get_clocks]]
if {$p != 10.000} { error "clock period is $p ns, expected the 10 ns implementation" }
read_saif -strip_path apatb_harris_hls_top $saif
report_power -file $rpt -xpe [file rootname $rpt].xpe
