"""Same Gaussian circuit, two uses: as a smoother (field task: denoising, exp/controls_sweep.py) and as
the front end of the segmentation pipeline (decision task: topology after Otsu + opening,
exp/seg_sweep.py). PROPOSAL (both pipelines).

Usage: python cross_verdict.py <controls gauss_summary.csv> <seg seg_summary.csv>
Verdicts use the margins fixed before the data: smoother non-inferior if the 95% CI lower end of
the denoising PSNR change > -0.1 dB (and -0.25); front end non-inferior if the 95% CI upper end of the
relative component-count error < 0.01 (and 0.02). Field PSNR is the Gaussian output's PSNR against
exact (smoother sweep: noisy input; segmentation sweep: clean input; both are listed).
"""
import sys

import numpy as np
import pandas as pd

G = pd.read_csv(sys.argv[1])
S = pd.read_csv(sys.argv[2])
S = S[S.config.str.startswith("g:")].assign(config=lambda d: d.config.str[2:])
D = G.merge(S, on="config", suffixes=("_ctrl", "_seg"), validate="one_to_one")
assert len(D) == len(G) == 85, (len(D), len(G))
for dg, ds in ((0.1, 0.01), (0.25, 0.02)):
    sm = D.dpsnr_dn_lo > -dg
    fe = D.comp_err_hi < ds
    print(f"margins: smoother {dg} dB, front end {ds}")
    print(pd.crosstab(sm.rename("smoother non-inferior"), fe.rename("front end non-inferior")).to_string())
    flip = D[sm & ~fe].sort_values("psnr_field", ascending=False)
    print(f"  fine as a smoother but not as a segmentation front end: {len(flip)}; field PSNR "
          f"{flip.psnr_field.min():.1f}-{flip.psnr_field.replace(np.inf, np.nan).max():.1f} dB")
    print(flip[["config", "psnr_field", "psnr_gauss", "dpsnr_dn", "dpsnr_dn_lo", "comp_err", "comp_err_hi",
                "topo_changed_frac", "mean_abs_dt"]].round(4).to_string(index=False))
    print()
