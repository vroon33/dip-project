"""'Safe PSNR' per operator: the PSNR above which every design is non-inferior on the task (margins
fixed before the data), i.e. the PSNR of the highest-PSNR inferior design. A PSNR acceptance rule
calibrated per operator would need a threshold above it. Also: how many non-inferior designs lie
at or below it (the false rejects such a calibrated rule still makes), and the design counts.
PROPOSAL: the Harris, control and segmentation pipelines are not agreed with the team.

Usage: python safe_psnr.py <work dir>
Designs with infinite PSNR (bit-identical to exact) are non-inferior by construction and excluded.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd


def row(name, psnr, ok, margin):
    f = np.isfinite(psnr)
    psnr, ok = psnr[f], ok[f]
    bad = psnr[~ok]
    safe = float(bad.max()) if len(bad) else -np.inf
    return dict(operator=name, margin=margin, designs=int(len(psnr)), non_inferior=int(ok.sum()),
                safe_psnr_dB=safe, non_inferior_at_or_below_safe=int((ok & (psnr <= safe)).sum()),
                accepted_by_30dB=int((psnr >= 30).sum()), false_accepts_30dB=int(((psnr >= 30) & ~ok).sum()),
                false_rejects_30dB=int(((psnr < 30) & ok).sum()))


def main(work):
    W = Path(work)
    rows = []
    for sub, lab in (("sweep", "Sobel raw (BSDS ODS F)"), ("sweep_smooth", "Sobel smoothed (BSDS ODS F)")):
        S = pd.read_csv(W / f"results/{sub}/pareto_table.csv")
        S = S[S.identical_to.isna() & (S.config != "exact")]
        psnr = S.psnr255_pooled.to_numpy(float)
        for d in (0.005, 0.01):
            rows.append(row(lab, psnr, (S.ci95_lo > -d).to_numpy(), f"ODS F {d}"))
    H = pd.read_csv(W / "results/harris/pareto_table.csv")
    H = H[H.config != "exact"]
    for d in (0.005, 0.01):
        rows.append(row("Harris (repeatability)", H.psnr_R_pooled.to_numpy(float), (H.ci95_lo > -d).to_numpy(),
                        f"rep {d}"))
    G = pd.read_csv(W / "results/controls/gauss_summary.csv")
    G = G[G.config != "exact"]
    for d in (0.1, 0.25):
        rows.append(row("Gaussian control (denoising)", G.psnr_field.to_numpy(float), (G.dpsnr_dn_lo > -d).to_numpy(),
                        f"{d} dB"))
    T = pd.read_csv(W / "results/controls/dct_summary.csv")
    T = T[~T.config.isin(["exact", "float"])]
    for d in (1.0, 2.0):
        rows.append(row("DCT control (JPEG BD-rate)", T.psnr_field.to_numpy(float),
                        (T.bd_rate_hi < d).to_numpy(), f"BD-rate {d}%"))
    Sg = pd.read_csv(W / "results/seg/seg_summary.csv")
    Sg = Sg[Sg.config.str.startswith("g:") & (Sg.config != "g:exact")]
    for d in (0.01, 0.02):
        rows.append(row("Gaussian -> Otsu -> opening (components)", Sg.psnr_gauss.to_numpy(float),
                        (Sg.comp_err_hi < d).to_numpy(), f"comp err {d}"))
    R = pd.DataFrame(rows)
    pd.set_option("display.width", 250)
    print(R.round(2).to_string(index=False))


if __name__ == "__main__":
    main(sys.argv[1])
