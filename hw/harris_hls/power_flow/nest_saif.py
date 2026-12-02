"""Re-nest a SAIF file from the netlist simulation so that its hierarchy matches the routed OOC
design. The simulation instance apatb_harris_hls_top/AESL_inst_harris_hls is the module
the IP module bd_0_hls_inst_0 (renamed harris_hls for the simulation), which sits at bd_0_i/hls_inst
under the routed top bd_0_wrapper.
Usage: python3 nest_saif.py in.saif out.saif"""
import re
import sys
s = open(sys.argv[1]).read()
assert "\\(" not in s and "\\)" not in s, "escaped parentheses in names would break the matching below"
hits = list(re.finditer(r"\(INSTANCE\s+AESL_inst_harris_hls\s", s))
assert len(hits) == 1, f"expected exactly one AESL_inst_harris_hls instance, found {len(hits)}"
i = hits[0].start(); key_len = hits[0].end() - i - 1   # keep the whitespace after the name
depth, j = 0, i
while True:                      # find the matching close parenthesis of this INSTANCE
    c = s[j]
    if c == "(":
        depth += 1
    elif c == ")":
        depth -= 1
        if depth == 0:
            break
    j += 1
out = s[:i] + "(INSTANCE bd_0_i (INSTANCE hls_inst" + s[i + key_len:j + 1] + ")" + s[j + 1:]
assert out.count("(") == out.count(")")
open(sys.argv[2], "w").write(out)
print("nested", i, j)
