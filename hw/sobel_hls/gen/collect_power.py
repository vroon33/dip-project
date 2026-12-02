"""Collect SAIF-based post-route power (run_power.sbatch) into a CSV.

Usage: python gen/collect_power.py <builds dir> <out.csv>
Reads builds/<cfg>/power/saif_power.xpe (Vivado report_power -xpe, full precision) and
saif_power.rpt (confidence level, matched nets). Dynamic power = sum over supplies of
voltage x dynamic current (icc); static = sum of voltage x quiescent current (iccq).
Per-type dynamic power from the XPE blocks: clocks, logic (LUT/carry/FF/SRL), BRAM, DSP; rest_mW =
dynamic - their sum (routing signals and anything else).
Only reports from 10 ns implementations at 100 MHz are accepted.
"""
import csv
import re
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

rows = []
for b in sorted(Path(sys.argv[1]).iterdir()):
    x = b / "power" / "saif_power.xpe"
    if not x.exists():
        continue
    t = ET.parse(x).getroot()
    assert t.get("activityLevel") == "simulation" and t.get("designState") == "routed", b.name
    src = t.findall("./ENVIRONMENT/VOLTAGESOURCES/SOURCE")
    dyn = sum(float(s.get("voltage")) * float(s.get("icc")) for s in src)
    sta = sum(float(s.get("voltage")) * float(s.get("iccq")) for s in src)
    clk = t.findall(".//BLOCKTYPE[@name='Clocks']/CLOCK")
    assert len(clk) == 1 and abs(float(clk[0].get("freq")) - 100.0) < 1e-3, (b.name, [c.get("freq") for c in clk])

    def total(bt):  # elements that carry a power attribute (no such element nests inside another)
        els = t.findall(f".//BLOCKTYPE[@name='{bt}']//*[@power]")
        assert not any(c.get("power") is not None for e in els for c in e.iter() if c is not e), bt
        return sum(float(e.get("power")) for e in els)
    rpt = (b / "power" / "saif_power.rpt").read_text()
    conf = re.search(r"^\| Confidence Level\s+\|\s+(\w+)", rpt, re.M).group(1)
    m = re.search(r"^\| Design Nets Matched\s+\|\s+\d+%\s+\((\d+)/(\d+)\)", rpt, re.M)
    parts = dict(clock_mW=1e3 * total("Clocks"), logic_mW=1e3 * total("LOGIC"),
                 bram_mW=1e3 * total("BRAM"), dsp_mW=1e3 * total("DSP"))
    rows.append(dict(config=b.name, dyn_mW=1e3 * dyn, static_mW=1e3 * sta, **parts,
                     rest_mW=1e3 * dyn - sum(parts.values()),  # signals and anything else not in the typed blocks
                     confidence=conf, nets_matched=int(m.group(1)), nets_total=int(m.group(2))))
with open(sys.argv[2], "w", newline="") as fp:
    w = csv.DictWriter(fp, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
for r in rows:
    print(f"{r['config'][:60]:60s} dyn {r['dyn_mW']:7.3f} mW (clk {r['clock_mW']:.3f} logic {r['logic_mW']:.3f} "
          f"bram {r['bram_mW']:.3f} dsp {r['dsp_mW']:.3f})  {r['confidence']} {r['nets_matched']}/{r['nets_total']}")
