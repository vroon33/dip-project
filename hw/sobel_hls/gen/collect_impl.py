"""Merge Vivado post-route results (comp/hls/impl/report/verilog/export_impl.rpt) with the csynth
estimates in csynth_estimates.csv.
Usage: python gen/collect_impl.py builds csynth_estimates.csv out.csv [report dir, relative to the build]
The report dir defaults to impl_report_10ns (the copy that run_fmax.sbatch saves before it re-runs
Vivado at another clock in the same comp/ folder) and falls back to comp/hls/impl/report/verilog
only when that copy does not exist."""
import csv, re, sys
from pathlib import Path

builds, est_csv, out = Path(sys.argv[1]), sys.argv[2], sys.argv[3]
rep = sys.argv[4] if len(sys.argv) > 4 else None
est = {r["config"]: r for r in csv.DictReader(open(est_csv))}
rows = []
for cfg in sorted(est):
    d = builds / cfg / (rep or "impl_report_10ns")
    if rep is None and not d.exists():
        d = builds / cfg / "comp/hls/impl/report/verilog"
    rpt = d / "export_impl.rpt"
    t = rpt.read_text()
    assert re.search(r"^\| Target\s+\|\s+10\.000", t, re.M), f"{rpt}: not a 10 ns run"
    g = lambda pat: re.search(pat, t, re.M).group(1)
    r = dict(config=cfg,
             LUT_post=int(g(r"^LUT:\s+(\d+)")), FF_post=int(g(r"^FF:\s+(\d+)")),
             DSP_post=int(g(r"^DSP:\s+(\d+)")), BRAM_post=int(g(r"^BRAM:\s+(\d+)")),
             SRL_post=int(g(r"^SRL:\s+(\d+)")),
             target_ns=float(g(r"^\| Target\s+\|\s+([\d.]+)")),
             period_postsyn_ns=float(g(r"^\| Post-Synthesis\s+\|\s+([\d.]+)")),
             period_postroute_ns=float(g(r"^\| Post-Route\s+\|\s+([\d.]+)")),
             timing_met="Timing was met" in t,
             LUT_csynth=int(est[cfg]["LUT"]), FF_csynth=int(est[cfg]["FF"]),
             est_clock_ns_csynth=float(est[cfg]["est_clock_ns"]))
    rows.append(r)
with open(out, "w", newline="") as fp:
    w = csv.DictWriter(fp, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
for r in rows:
    print(f"{r['config'][:60]:60s} LUT {r['LUT_csynth']:5d} -> {r['LUT_post']:4d}  FF {r['FF_csynth']:4d} -> "
          f"{r['FF_post']:4d}  period {r['period_postroute_ns']:.3f} ns  met={r['timing_met']}")
