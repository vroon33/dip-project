"""Do the EvoApproxLib ASIC area/power figures predict FPGA cost? Single-slot adder swaps only.

Usage: python gen/asic_vs_fpga.py <postroute.csv> <lib_params.csv> [power.csv]
For every config exact+<slot>=<circuit>: post-route LUT and FF (10 ns) against the library's
PDK45 area and power of that circuit (header values, 45 nm). Spearman rank correlation per slot,
and how many swaps cost more LUTs than the exact design.
"""
import sys
import pandas as pd
from scipy.stats import spearmanr

H = pd.read_csv(sys.argv[1]); L = pd.read_csv(sys.argv[2])
P = pd.read_csv(sys.argv[3]) if len(sys.argv) > 3 else None
ex = H[H.config == "exact"].iloc[0]
rows = []
for r in L.itertuples():
    cfg = {"u8": f"exact+u8={r.circuit}", "u12": f"exact+u12g={r.circuit}+u12m={r.circuit}",
           "s12": f"exact+s12={r.circuit}"}[r.slot]
    h = H[H.config == cfg].iloc[0]
    d = dict(slot=r.slot, circuit=r.circuit, area45=r.PDK45_AREA, pwr45=r.PDK45_PWR, mae=r.MAE,
             LUT=h.LUT_post, FF=h.FF_post, dLUT=h.LUT_post - ex.LUT_post, dFF=h.FF_post - ex.FF_post)
    if P is not None and (P.config == cfg).any():
        d["dyn_mW"] = P[P.config == cfg].dyn_mW.iloc[0]
    rows.append(d)
D = pd.DataFrame(rows)
print(f"exact: {ex.LUT_post} LUT, {ex.FF_post} FF")
for s, g in D.groupby("slot", sort=False):
    rho, p = spearmanr(g.area45, g.LUT)
    line = (f"{s:4s} n={len(g):2d}  LUT {g.LUT.min()}..{g.LUT.max()}  more LUTs than exact: {int((g.dLUT > 0).sum())}"
            f"  equal: {int((g.dLUT == 0).sum())}  fewer: {int((g.dLUT < 0).sum())}"
            f"  Spearman(area45, LUT) = {rho:+.2f} (p = {p:.2g})")
    if "dyn_mW" in g and g.dyn_mW.notna().all():
        r2, p2 = spearmanr(g.pwr45, g.dyn_mW)
        line += f"  Spearman(pwr45, dyn power) = {r2:+.2f} (p = {p2:.2g})"
    print(line)
    print(g.sort_values("area45")[["circuit", "area45", "pwr45", "mae", "LUT", "dLUT", "FF"]].to_string(index=False))
