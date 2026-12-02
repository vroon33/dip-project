"""Harris corner detector, approximation sweep on the Oxford affine set (8 sequences x 6 images).
PROPOSAL: the Harris datapath (py/harris_ref.py) and the metrics (py/harris_eval.py) are not
agreed with the team.

Usage: python harris_sweep.py <oxford dir> <out prefix> [n_top] [n_workers]

Reference design: k = 41/1024 (3 CSD digits), no gradient shift, exact '*' and '+'.
Configs (one change at a time): k with 1 and 2 CSD digits; gradient shift s = 1..6; each
approximate 11x11 multiplier (slot m11); four Sobel adder configs (u8 8BB/8LL, u12 0FY/013).
Per config and image: top-n_top corners (default 1000).
Metrics:
  field   : PSNR of R against the reference R over the valid region, peak = max |R_ref| of that
            image, with R scaled back by 2^(4s) for shift s (so a pure scale change costs nothing)
  fidelity: corner recall/precision against the reference corners of the same image (one-to-one
            within 1.5 px), and the fraction of reference corners reproduced at the exact pixel
  task    : repeatability image 1 -> image j (j = 2..6) with the ground-truth homography,
            eps = 1.5 px, origin offset 0 (exp/harris_coords.py)
  product error: signed mean and MAE of the m11 products on this data (exact config's operands)
Outputs <out>_per_image.csv, <out>_pairs.csv, <out>_summary.csv.
"""
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
from skimage.io import imread

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "py"))
import arith_ref as A  # noqa: E402
import harris_eval as HE  # noqa: E402
import harris_ref as HR  # noqa: E402

MULTS = ["mul11u_003", "mul11u_005", "mul11u_02M", "mul11u_06R", "mul11u_07G", "mul11u_0AG",
         "mul11u_0CV", "mul11u_0CY", "mul11u_0DX", "mul11u_0F3"]
CONFIGS = {"exact": {}}
CONFIGS.update({f"k{d}csd": dict(kn=HR.K_CSD[d][0], K=HR.K_CSD[d][1]) for d in (1, 2)})
CONFIGS.update({f"shift{s}": dict(shift=s) for s in range(1, 7)})
CONFIGS.update({f"m11={m}": dict(mult=m) for m in MULTS})
CONFIGS.update({"u8=add8u_8BB": dict(adders={"u8": "add8u_8BB"}), "u8=add8u_8LL": dict(adders={"u8": "add8u_8LL"}),
                "u12=add12u_0FY": dict(adders={"u12g": "add12u_0FY"}),
                "u12=add12u_013": dict(adders={"u12g": "add12u_013"})})
# u12 in Harris: only the '+2p' sums (u12g) exist; there is no magnitude sum (u12m) in Harris.


def gray(path):
    im = imread(path)
    return im if im.ndim == 2 else A.to_gray(im)


def run_image(args):
    root, seq, i, n_top = args
    ext = "pgm" if (root / seq / "img1.pgm").exists() else "ppm"
    img = gray(root / seq / f"img{i}.{ext}")
    out, pts = [], {}
    R0, inter0 = HR.response(img)
    v = (slice(2, -2), slice(2, -2))
    peak = float(np.abs(R0[v]).max())   # float: the int64 square would overflow (|R| ~ 2^58)
    # product error of each multiplier on the exact design's operands (|Ix|, |Iy| of this image)
    ax, ay = np.abs(inter0["gx"]), np.abs(inter0["gy"])
    perr = {}
    for m in MULTS:
        e = np.concatenate([(HR.mul_m11(x, y, m) - x * y).ravel() for x, y in ((ax, ax), (ay, ay), (ax, ay))])
        perr[m] = (float(e.mean()), float(np.abs(e).mean()), e.size)
    for name, kw in CONFIGS.items():
        R, inter = HR.response(img, **kw)
        assert inter["wraps"] == 0
        s = kw.get("shift", 0)
        err = (R[v].astype(np.float64) * 2.0 ** (4 * s) - R0[v])
        mse = float(np.mean(err ** 2))
        p = HR.corners(R, n_top)
        pts[name] = p
        row = dict(seq=seq, img=i, config=name, n_corners=len(p), psnr_R=10 * np.log10(peak ** 2 / mse) if mse else np.inf,
                   mse_R=mse, peak_R=float(peak))
        if "mult" in kw:
            row.update(prod_bias=perr[kw["mult"]][0], prod_mae=perr[kw["mult"]][1], prod_n=perr[kw["mult"]][2])
        out.append(row)
    for row in out:
        f = HE.corner_fidelity(pts["exact"], pts[row["config"]])
        row.update(fid_recall=f["recall"], fid_precision=f["precision"], fid_exact=f["exact_frac"])
    return out, {(seq, i, c): p for c, p in pts.items()}, img.shape


def main(root, out, n_top=1000, workers=4):
    root = Path(root)
    seqs = sorted(p.name for p in root.iterdir() if p.is_dir() and not p.name.startswith("dl_"))
    jobs = [(root, s, i, n_top) for s in seqs for i in range(1, 7)]
    with Pool(workers) as pool:
        res = pool.map(run_image, jobs)
    rows = [r for rr, _, _ in res for r in rr]
    pts, shapes = {}, {}
    for (_, p, sh), (_, s, i, _) in zip(res, jobs):
        pts.update(p); shapes[(s, i)] = sh
    P = pd.DataFrame(rows); P.to_csv(f"{out}_per_image.csv", index=False)
    pairs = []
    for s in seqs:
        for j in range(2, 7):
            Hm = HE.load_h(root / s / f"H1to{j}p")
            for c in CONFIGS:
                r = HE.repeatability(pts[(s, 1, c)], pts[(s, j, c)], Hm, shapes[(s, 1)], shapes[(s, j)], 1.5, 0)
                pairs.append(dict(seq=s, j=j, config=c, **r))
    Q = pd.DataFrame(pairs); Q.to_csv(f"{out}_pairs.csv", index=False)
    S = P.groupby("config").agg(psnr_R_mean=("psnr_R", "mean"), fid_recall=("fid_recall", "mean"),
                                fid_exact=("fid_exact", "mean"), prod_bias=("prod_bias", "mean"),
                                prod_mae=("prod_mae", "mean"))
    S["psnr_R_pooled"] = P.groupby("config").apply(lambda g: 10 * np.log10(np.mean(g.peak_R ** 2) / g.mse_R.mean())
                                                   if g.mse_R.mean() else np.inf)
    S["rep_mean"] = Q.groupby("config")["rep"].mean()
    ex = Q[Q.config == "exact"].set_index(["seq", "j"])["rep"]
    S["rep_minus_exact"] = Q.groupby("config").apply(lambda g: float((g.set_index(["seq", "j"])["rep"] - ex).mean()))
    S["rep_wins"] = Q.groupby("config").apply(lambda g: int(((g.set_index(["seq", "j"])["rep"] - ex) > 0).sum()))
    S["rep_losses"] = Q.groupby("config").apply(lambda g: int(((g.set_index(["seq", "j"])["rep"] - ex) < 0).sum()))
    S = S.loc[list(CONFIGS)]
    S.to_csv(f"{out}_summary.csv")
    pd.set_option("display.width", 250)
    print(f"{len(seqs)} sequences, {len(jobs)} images, {len(Q) // len(CONFIGS)} pairs, top {n_top} corners")
    print(S.round(4).to_string())


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else 1000,
         int(sys.argv[4]) if len(sys.argv) > 4 else 4)
