# Write the post-route functional-simulation netlist of the OOC design and a vectorless power report.
# Usage: vivado -mode batch -source netlist.tcl -tclargs <routed.dcp> <netlist.v> <vectorless.rpt>
lassign $argv dcp nl rpt
open_checkpoint $dcp
puts "TOP [get_property TOP [current_design]] PORTS [lsort [get_ports]]"
write_verilog -mode funcsim -force $nl
report_power -file $rpt
