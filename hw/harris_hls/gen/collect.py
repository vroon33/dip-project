"""Collect Harris post-route results (10 ns) and verification status per build.
Usage: python gen/collect.py <builds dir> <out.csv>"""
import csv, re, sys
from pathlib import Path
rows = []
for b in sorted(Path(sys.argv[1]).iterdir()):
    rpt = b / "impl_report_10ns" / "export_impl.rpt"
    if not rpt.exists():
        print(f"{b.name}: no post-route report"); continue
    t = rpt.read_text()
    assert re.search(r"^\| Target\s+\|\s+10\.000", t, re.M), b.name
    g = lambda pat, s=t: re.search(pat, s, re.M).group(1)
    csim = (b / "csim.log").read_text()
    cos = (b / "comp/hls/sim/report/harris_hls_cosim.rpt").read_text()
    syn = (b / "csynth.log").read_text()
    rows.append(dict(config=b.name, csim_pass=len(re.findall(r": PASS \(0 mismatches", csim)),
                     cosim="Pass" if re.search(r"\|\s*Verilog\|\s*Pass\|", cos) else "FAIL",
                     ii=int(re.search(r"Final II = (\d+)", syn).group(1)), depth=int(re.search(r"Depth = (\d+)", syn).group(1)),
                     LUT_post=int(g(r"^LUT:\s+(\d+)")), FF_post=int(g(r"^FF:\s+(\d+)")),
                     DSP_post=int(g(r"^DSP:\s+(\d+)")), BRAM_post=int(g(r"^BRAM:\s+(\d+)")),
                     period_postroute_ns=float(g(r"^\| Post-Route\s+\|\s+([\d.]+)")), timing_met="Timing was met" in t))
with open(sys.argv[2], "w", newline="") as fp:
    w = csv.DictWriter(fp, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
for r in rows:
    print(f"{r['config']:18s} csim {r['csim_pass']}/8 cosim {r['cosim']} II {r['ii']} depth {r['depth']}  "
          f"LUT {r['LUT_post']:5d} FF {r['FF_post']:5d} DSP {r['DSP_post']:3d} BRAM {r['BRAM_post']:3d}  "
          f"{r['period_postroute_ns']:.3f} ns met={r['timing_met']}")
