"""RQ4 on natural images: does the PSNR/task divergence depend on image statistics, so that
single-image validation is unsafe? Segmentation pipeline (exp/seg_sweep.py), 50 BSDS val images.
PROPOSAL (pipeline and metrics).

Usage: python rq4_images.py <BSDS500 data dir> <seg_per_image.csv> <out prefix>

Per image (exact design):
  contrast   : RMS contrast, std of the gray image / 255
  edge_dens  : fraction of interior pixels with exact Sobel M >= 300 (the raw ODS threshold)
  near_t     : fraction of valid pixels of the exact Gaussian output within +-1 of the exact Otsu
               threshold t (pixels a 1-level error can flip: the threshold-proximity mechanism)
  n_comp     : components of the exact pipeline output
Per image, over the Gaussian configs whose front-end PSNR on THAT image is >= 50 dB:
  fragility  : fraction of them that change the topology (component count or Euler number)
Spearman correlations (n = 50) of fragility with each statistic. Single-image validation: for
each config, the probability that one randomly chosen image shows no topology change
(1 - topo_changed_frac), listed for configs whose pooled front-end PSNR is >= 50 dB.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from skimage.io import imread

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "py"))
import arith_ref as A  # noqa: E402
import controls_ref as CR  # noqa: E402
import seg_ref as S  # noqa: E402


def main(data, per_image, out):
    data = Path(data)
    P = pd.read_csv(per_image, dtype={"image": str})
    P = P[P.config.str.startswith("g:")].copy()
    P["psnr_img"] = np.where(P.mse_gauss > 0, 10 * np.log10(255 ** 2 / P.mse_gauss.clip(lower=1e-300)), np.inf)
    rows = []
    for iid, g in P.groupby("image"):
        img = A.to_gray(imread(data / "images" / "val" / f"{iid}.jpg"))
        G = CR.gaussian(img)[0]
        t = S.otsu_threshold(G[S.VALID])
        v = G[S.VALID].astype(np.int64)
        M = A.sobel(img, 300)["mag"]
        hi = g[(g.psnr_img >= 50) & (g.config != "g:exact")]
        rows.append(dict(image=iid, contrast=img.std() / 255, edge_dens=float((M[1:-1, 1:-1] >= 300).mean()),
                         near_t=float((np.abs(v - t) <= 1).mean()), t=t,
                         n_comp=int(g[g.config == "g:exact"].n_comp.iloc[0]),
                         n_hi=len(hi), fragility=float(hi.topo_changed.mean())))
    R = pd.DataFrame(rows)
    R.to_csv(f"{out}_per_image.csv", index=False)
    pd.set_option("display.width", 200)
    print(f"{len(R)} images; configs with per-image front-end PSNR >= 50 dB: {R.n_hi.min()}-{R.n_hi.max()} per image")
    print(R.describe().round(4).to_string())
    for s in ("contrast", "edge_dens", "near_t", "n_comp"):
        rho, p = spearmanr(R[s], R.fragility)
        print(f"Spearman(fragility, {s}) = {rho:+.3f} (p = {p:.2g})")
    C = P.groupby("config").agg(mse=("mse_gauss", "mean"), topo=("topo_changed", "mean"))
    C["psnr_pooled"] = np.where(C.mse > 0, 10 * np.log10(255 ** 2 / C.mse.clip(lower=1e-300)), np.inf)
    C = C[(C.psnr_pooled >= 50) & np.isfinite(C.psnr_pooled)].sort_values("psnr_pooled", ascending=False)
    C["p_single_image_pass"] = 1 - C.topo
    print("\nSingle-image validation (configs with pooled front-end PSNR >= 50 dB): probability that a random "
          "image shows no topology change")
    print(C[["psnr_pooled", "topo", "p_single_image_pass"]].round(3).to_string())


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], sys.argv[3])
