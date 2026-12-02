"""Collect csynth ESTIMATES for every build into a CSV and a Markdown table.

Usage: python collect_csynth.py <sobel_hls_dir>
Reads builds/<cfg>/comp/hls/syn/report/sobel_hls_csynth.xml (+ csim.log for the PASS line).
These are HLS estimates, not post-route numbers.
"""
import csv
import re
import sys
import xml.etree.ElementTree as ET
from pathlib import Path


def main(root):
    root = Path(root)
    rows = []
    for b in sorted((root / "builds").iterdir()):
        x = b / "comp/hls/syn/report/sobel_hls_csynth.xml"
        if not x.exists():
            print(f"missing report: {x}")
            continue
        t = ET.parse(x).getroot()
        res = t.find("AreaEstimates/Resources")
        avail = t.find("AreaEstimates/AvailableResources")
        csim = (b / "csim.log").read_text()
        fm = re.search(r"Estimated Fmax: ([0-9.]+) MHz", (b / "csynth.log").read_text())
        cos = (b / "cosim.log").read_text() if (b / "cosim.log").exists() else ""
        crpt = b / "comp/hls/sim/report/sobel_hls_cosim.rpt"
        cmax = ""
        if crpt.exists():
            m = re.search(r"\|\s*Verilog\|\s*Pass\|\s*(\d+)\|\s*(\d+)\|\s*(\d+)\|", crpt.read_text())
            cmax = m.group(3) if m else ""
        rows.append({
            "config": b.name,
            "part": t.findtext("UserAssignments/Part"),
            "target_ns": t.findtext("UserAssignments/TargetClockPeriod"),
            "est_clock_ns": t.findtext("PerformanceEstimates/SummaryOfTimingAnalysis/EstimatedClockPeriod"),
            "lat_worst_cycles": t.findtext("PerformanceEstimates/SummaryOfOverallLatency/Worst-caseLatency"),
            **{k: res.findtext(k) for k in ("LUT", "FF", "DSP", "BRAM_18K", "URAM")},
            **{f"avail_{k}": avail.findtext(k) for k in ("LUT", "FF", "DSP", "BRAM_18K")},
            "est_fmax_mhz_tool": fm.group(1) if fm else "",
            "csim": "PASS" if f'CONFIG {b.name}: TEST PASSED' in csim else "FAIL",
            "cosim": "PASS" if "C/RTL co-simulation finished: PASS" in cos else ("FAIL" if cos else "not run"),
            "cosim_max_latency_cycles": cmax,
        })
    out = root / "csynth_estimates.csv"
    with open(out, "w", newline="") as fp:
        w = csv.DictWriter(fp, fieldnames=list(rows[0]))
        w.writeheader(); w.writerows(rows)
    print("| Config | csim | cosim | LUT | FF | DSP | BRAM_18K | Est. clock (ns) | Est. Fmax (MHz, tool) | RTL latency, 512x512 (cycles) |")
    print("| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |")
    for r in rows:
        print(f"| `{r['config']}` | {r['csim']} | {r['cosim']} | {r['LUT']} | {r['FF']} | {r['DSP']} | {r['BRAM_18K']} | "
              f"{r['est_clock_ns']} | {r['est_fmax_mhz_tool']} | {r['cosim_max_latency_cycles']} |")
    print(f"\npart {rows[0]['part']}, target {rows[0]['target_ns']} ns, available LUT {rows[0]['avail_LUT']}, "
          f"FF {rows[0]['avail_FF']}, DSP {rows[0]['avail_DSP']}, BRAM_18K {rows[0]['avail_BRAM_18K']}; "
          f"worst-case latency {rows[0]['lat_worst_cycles']} cycles (1024x1024 trip count)")


if __name__ == "__main__":
    main(sys.argv[1])
