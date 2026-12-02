"""Collect post-route results (10 ns, Vivado OOC via vitis-run --impl) and verification status of
every build folder of one HLS kernel (gauss_hls, dct_hls, otsu_hls, open_hls).

Usage: python collect_postroute.py <builds dir> <top function> <n vector sets> <out.csv>
Per build: csim sets passed (lines ': PASS (' in csim.log), cosim status (<top>_cosim.rpt), every
pipelined loop's final II and depth (csynth.log; ii_max = the largest), post-route LUT, FF, DSP,
BRAM, SRL, post-route period and whether timing was met. Builds without a post-route report are
listed and skipped. The 10 ns target is asserted.
"""
import csv
import re
import sys
from pathlib import Path


def main(bdir, top, nsets, out):
    rows, missing = [], []
    for b in sorted(Path(bdir).iterdir()):
        rpt = b / "impl_report_10ns" / "export_impl.rpt"
        if not rpt.exists():
            missing.append(b.name)
            continue
        t = rpt.read_text()
        assert re.search(r"^\| Target\s+\|\s+10\.000", t, re.M), b.name
        g = lambda pat: re.search(pat, t, re.M).group(1)  # noqa: E731
        csim = (b / "csim.log").read_text()
        cos = (b / "comp" / "hls" / "sim" / "report" / f"{top}_cosim.rpt").read_text()
        syn = (b / "csynth.log").read_text()
        loops = re.findall(r"Final II = (\d+), Depth = (\d+), loop '(\w+)'", syn)
        assert loops, b.name
        rows.append(dict(config=b.name, csim_pass=len(re.findall(r": PASS \(", csim)), csim_sets=nsets,
                         cosim="Pass" if re.search(r"\|\s*Verilog\|\s*Pass\|", cos) else "FAIL",
                         ii_max=max(int(i) for i, _, _ in loops),
                         loops=";".join(f"{n}:II{i}/D{d}" for i, d, n in loops),
                         LUT_post=int(g(r"^LUT:\s+(\d+)")), FF_post=int(g(r"^FF:\s+(\d+)")),
                         DSP_post=int(g(r"^DSP:\s+(\d+)")), BRAM_post=int(g(r"^BRAM:\s+(\d+)")),
                         SRL_post=int(g(r"^SRL:\s+(\d+)")),
                         period_postroute_ns=float(g(r"^\| Post-Route\s+\|\s+([\d.]+)")),
                         timing_met="Timing was met" in t))
    with open(out, "w", newline="") as fp:
        w = csv.DictWriter(fp, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    bad = [r["config"] for r in rows if r["csim_pass"] != nsets or r["cosim"] != "Pass" or not r["timing_met"]]
    for r in rows:
        print(f"{r['config'][:24]:24s} csim {r['csim_pass']}/{nsets} cosim {r['cosim']} II {r['ii_max']}  "
              f"LUT {r['LUT_post']:5d} FF {r['FF_post']:5d} DSP {r['DSP_post']:3d} BRAM {r['BRAM_post']:3d}  "
              f"{r['period_postroute_ns']:.3f} ns met={r['timing_met']}  [{r['loops']}]")
    print(f"\n{len(rows)} builds collected; without a post-route report: {missing}")
    print(f"not (csim all sets, cosim Pass, timing met): {bad}")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4])
