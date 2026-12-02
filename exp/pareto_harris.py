"""Cost against quality for the Harris sweep: does a PSNR acceptance rule pick a design on the
Pareto front of hardware cost against task quality? (proposal objective 2, Harris)
PROPOSAL: the Harris datapath and metrics are not agreed with the team.

Usage: python pareto_harris.py <harris out prefix> <postroute.csv> <out prefix> [power.csv]
  <harris out prefix>: outputs of exp/harris_sweep.py (<prefix>_summary.csv, <prefix>_pairs.csv)

Cost: post-route LUTs at the 10 ns target (hw/harris_hls/postroute.csv; DSP and BRAM are listed
next to it, because the exact products use DSP48 blocks and the approximate multipliers do not)
and, if given, dynamic power at 100 MHz from SAIF (hw/harris_hls/power.csv), which includes the
DSP and BRAM activity.
Quality metrics (from harris_sweep.py):
  psnr       : PSNR of R against exact R, pooled over the 48 images (psnr_R_pooled)
  fid_recall : recall of the exact design's top-1000 corners within 1.5 px (fidelity to exact)
  rep_mean   : repeatability, mean over the 40 image pairs (task quality, ground-truth homography)
Non-inferiority: 95% bootstrap CI of rep_mean(config) - rep_mean(exact). Resampling unit: the
sequence (8 sequences, all 5 pairs of a resampled sequence together), because the pairs of one
sequence share image 1. 10,000 resamples, seed 0. With only 8 clusters the percentile CI is rough.
Margins delta = 0.005 and 0.01 in repeatability. Unlike the Sobel margins, these were set
after the Python sweep results (harris_summary.csv) had been seen.
Rules compared (each picks the cheapest accepted design per cost; ties -> fewer LUT, FF):
  PSNR rule  : psnr >= 30 dB (the common acceptance rule)
  task rule  : CI lower end > -delta
  fidelity   : fid_recall >= 0.95
A config is on the cost/quality front if no other config has <= cost and > quality, or < cost and
>= quality.
"""
import sys

import numpy as np
import pandas as pd
from scipy.stats import kendalltau

NBOOT, SEED, RULE = 10000, 0, 30.0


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


def cluster_ci(Q):
    """Bootstrap CI of mean(rep - rep_exact) over pairs, resampling whole sequences."""
    W = Q.pivot_table(index=["seq", "j"], columns="config", values="rep")
    assert W.notna().all().all() and len(W) == 40
    d = W.sub(W["exact"], axis=0)
    seqs = sorted(d.index.get_level_values(0).unique())
    per_seq_sum = d.groupby(level=0).sum().loc[seqs]          # sum over the pairs of each sequence
    per_seq_n = d.groupby(level=0).size().loc[seqs].to_numpy()
    rng = np.random.default_rng(SEED)
    idx = rng.integers(0, len(seqs), (NBOOT, len(seqs)))
    boots = (per_seq_sum.to_numpy()[idx].sum(axis=1)) / per_seq_n[idx].sum(axis=1)[:, None]
    lo, hi = np.percentile(boots, [2.5, 97.5], axis=0)
    return pd.DataFrame({"rep_minus_exact": d.mean().to_numpy(), "ci95_lo": lo, "ci95_hi": hi},
                        index=d.columns)


def main(prefix, hw, out, power=None):
    S = pd.read_csv(f"{prefix}_summary.csv", index_col=0)
    Q = pd.read_csv(f"{prefix}_pairs.csv")
    C = cluster_ci(Q)
    assert np.allclose(C.loc[S.index, "rep_minus_exact"], S["rep_minus_exact"])
    S = S.join(C[["ci95_lo", "ci95_hi"]]).reset_index().rename(columns={"index": "config"})
    H = pd.read_csv(hw)[["config", "LUT_post", "FF_post", "DSP_post", "BRAM_post", "timing_met"]]
    assert H.timing_met.all()
    D = S.merge(H, on="config", how="inner", validate="one_to_one")
    assert len(D) == len(S) == 23, (len(D), len(S))
    costs = ["LUT_post"]
    if power:
        Pw = pd.read_csv(power)[["config", "dyn_mW", "confidence"]]
        assert set(Pw.config) == set(D.config), sorted(set(D.config) ^ set(Pw.config))
        assert (Pw.confidence == "High").all()
        D = D.merge(Pw[["config", "dyn_mW"]], on="config", validate="one_to_one")
        costs.append("dyn_mW")
    D["psnr"] = D["psnr_R_pooled"].replace(np.inf, 1e3)   # exact: infinite
    for cost in costs:
        for q in ("psnr", "fid_recall", "rep_mean"):
            D[f"front_{q}_{cost}"] = front(D, q, cost)
    D.sort_values("LUT_post").to_csv(f"{out}_table.csv", index=False)
    pd.set_option("display.width", 250); pd.set_option("display.max_rows", 500)
    print(f"{len(D)} configs, {NBOOT} sequence-bootstrap resamples (seed {SEED})")
    cols = ["config", "LUT_post", "FF_post", "DSP_post", "BRAM_post"] + (["dyn_mW"] if power else []) + \
        ["psnr", "fid_recall", "rep_mean", "rep_minus_exact", "ci95_lo", "ci95_hi"] + \
        [f"front_rep_mean_{c}" for c in costs]
    print(D.sort_values("LUT_post")[cols].round(4).to_string(index=False))
    ex = D[D.config == "exact"].iloc[0]
    print(f"\nexact: {ex.LUT_post} LUT, {ex.DSP_post} DSP, {ex.BRAM_post} BRAM"
          + (f", {ex.dyn_mW:.3f} mW" if power else "") + f", repeatability {ex.rep_mean:.4f}")
    rules = [(f"PSNR >= {RULE:g} dB", D.psnr >= RULE),
             ("task: non-inferior, delta 0.005", D.ci95_lo > -0.005),
             ("task: non-inferior, delta 0.01", D.ci95_lo > -0.01),
             ("fidelity: recall >= 0.95", D.fid_recall >= 0.95)]
    for cost in costs:
        print(f"\nCheapest accepted design by {cost}:")
        for name, mask in rules:
            p = pick(D, mask, cost)
            print(f"  {name:32s}: {int(mask.sum()):2d} accepted; {p.config} ({p.LUT_post} LUT, {p.DSP_post} DSP"
                  + (f", {p.dyn_mW:.3f} mW" if power else "") +
                  f", PSNR {p.psnr:.1f} dB, recall {p.fid_recall:.3f}, rep {p.rep_mean:.4f} "
                  f"[{p.ci95_lo:+.4f}, {p.ci95_hi:+.4f}]); on {cost}/rep front: {p[f'front_rep_mean_{cost}']}")
    A = D[D.config != "exact"]
    print()
    for a, b in [("psnr", "rep_mean"), ("psnr", "fid_recall"), ("fid_recall", "rep_mean")]:
        t, p = kendalltau(A[a], A[b])
        print(f"Kendall tau-b({a}, {b}) over {len(A)} approximate configs: {t:+.3f} (p = {p:.2g})")
    for cost in costs:
        t, p = kendalltau(A[cost], A["rep_mean"])
        print(f"Kendall tau-b({cost}, rep_mean) over {len(A)} approximate configs: {t:+.3f} (p = {p:.2g})")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4] if len(sys.argv) > 4 else None)
