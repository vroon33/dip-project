"""Cost against quality for the Sobel sweep: does a PSNR acceptance rule pick a design on the
Pareto front of hardware cost against task quality? (proposal objective 2)

Usage: python pareto_sweep.py <sweep_summary.csv> <postroute.csv> <out prefix> [psnr_rule_dB] [power.csv]

Cost: post-route LUTs at the 10 ns target (hw/sobel_hls/postroute.csv, Vivado OOC) and, if given,
dynamic power at 100 MHz from SAIF (hw/sobel_hls/power.csv, gen/collect_power.py).
Quality metrics (from analyze_sweep.py):
  psnr       : PSNR of M against exact M, peak 255, from the mean MSE over images (psnr255_pooled)
  fomT0     : Pratt FOM against the exact edge map at T = 300 (drop-in replacement)
  ods_F      : BSDS boundary F against human labels at the config's best threshold (ODS)
Rules compared (each picks the cheapest accepted design per cost; ties -> fewer LUT, FF):
  PSNR rule  : psnr >= rule (default 30 dB)
  task rule  : non-inferiority against human labels: the lower end of the 95% bootstrap CI of
               ODS(config) - ODS(exact) is above -delta, for delta = 0.005 and 0.01 in F
               (about 1% and 2% of exact's ODS F). Fixed before the real counts were seen.
  fidelity   : fomT0 >= 0.95
A config is on the cost/quality front if no other config has <= cost and > quality, or < cost and
>= quality.
"""
import sys

import numpy as np
import pandas as pd
from scipy.stats import kendalltau


def front(df, q, cost):
    on = []
    for r in df.itertuples():
        c, v = getattr(r, cost), getattr(r, q)
        dom = ((df[cost] <= c) & (df[q] > v)) | ((df[cost] < c) & (df[q] >= v))
        on.append(not dom.any())
    return np.array(on)


def pick(df, mask, cost):
    d = df[mask].sort_values([cost, "LUT_post", "FF_post", "config"])
    return d.iloc[0] if len(d) else None


def main(summ, hw, out, rule=30.0, power=None):
    S = pd.read_csv(summ)
    H = pd.read_csv(hw)[["config", "LUT_post", "FF_post", "period_postroute_ns", "timing_met"]]
    D = S.merge(H, on="config", how="inner", validate="one_to_one")
    missing = sorted(set(S.config) - set(H.config))
    costs = ["LUT_post"]
    if power:
        Pw = pd.read_csv(power)[["config", "dyn_mW"]]
        assert set(Pw.config) >= set(D.config), sorted(set(D.config) - set(Pw.config))
        D = D.merge(Pw, on="config", validate="one_to_one")
        costs.append("dyn_mW")
    D["psnr"] = D["psnr255_pooled"].replace(np.inf, 1e3)   # exact and aliases: infinite
    for cost in costs:
        for q in ("psnr", "fomT0_mean", "ods_F"):
            D[f"front_{q}_{cost}"] = front(D, q, cost)
    D.sort_values("LUT_post").to_csv(f"{out}_table.csv", index=False)
    pd.set_option("display.width", 250); pd.set_option("display.max_rows", 500)
    print(f"{len(D)} configs with post-route costs; without costs: {missing}")
    cols = ["config", "LUT_post", "FF_post"] + (["dyn_mW"] if power else []) + \
        ["psnr", "fomT0_mean", "ods_F", "ods_T", "ods_minus_exact", "ci95_lo", "ci95_hi"] + \
        [f"front_ods_F_{c}" for c in costs]
    print(D.sort_values("LUT_post")[cols].round(4).to_string(index=False))
    ex = D[D.config == "exact"].iloc[0]
    print(f"\nexact: {ex.LUT_post} LUT" + (f", {ex.dyn_mW:.3f} mW" if power else "") + f", ODS F {ex.ods_F:.4f}")
    rules = [(f"PSNR >= {rule:g} dB", D.psnr >= rule),
             ("task: non-inferior, delta 0.005", D.ci95_lo > -0.005),
             ("task: non-inferior, delta 0.01", D.ci95_lo > -0.01),
             ("fidelity: FOM(T0) >= 0.95", D.fomT0_mean >= 0.95)]
    for cost in costs:
        print(f"\nCheapest accepted design by {cost}:")
        for name, mask in rules:
            p = pick(D, mask, cost)
            print(f"  {name:32s}: {int(mask.sum()):3d} accepted; {p.config} ({p.LUT_post} LUT"
                  + (f", {p.dyn_mW:.3f} mW" if power else "") +
                  f", PSNR {p.psnr:.1f} dB, FOM {p.fomT0_mean:.3f}, ODS F {p.ods_F:.4f} "
                  f"[{p.ci95_lo:+.4f}, {p.ci95_hi:+.4f}]); on {cost}/ODS front: {p[f'front_ods_F_{cost}']}; "
                  f"on {cost}/FOM front: {p[f'front_fomT0_mean_{cost}']}")
    u = D[D.identical_to.isna() | (D.identical_to == "")]
    print()
    for a, b in [("psnr", "ods_F"), ("psnr", "fomT0_mean"), ("fomT0_mean", "ods_F")]:
        t, p = kendalltau(u[a], u[b])
        print(f"Kendall tau-b({a}, {b}) over {len(u)} distinct configs: {t:+.3f} (p = {p:.2g})")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], sys.argv[3], float(sys.argv[4]) if len(sys.argv) > 4 else 30.0,
         sys.argv[5] if len(sys.argv) > 5 else None)
