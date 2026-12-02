"""RQ4 on a controlled synthetic set: contrast and texture amplitude varied independently, every
Gaussian design run through the segmentation pipeline (Gaussian -> Otsu -> 3x3 opening).
PROPOSAL (synthetic set, pipeline and metrics).

Usage: python synth_rq4.py <out prefix> [workers=8]

Images (256 x 256, uint8, seeded): 12 random disks (radius 10-30 px) at gray 128 + c/2 on a
background at 128 - c/2, plus band-limited texture: white Gaussian noise smoothed with a Gaussian
of sigma 1.5 px, rescaled to standard deviation a, added, rounded and clipped.
  contrast c in {20, 40, 80, 160}; texture a in {0, 4, 8, 16}; 6 seeds per (c, a): 96 images.
Per image: near_t (fraction of valid smoothed pixels within +-1 of the exact Otsu threshold), the
exact component count, and for every Gaussian design whose front-end PSNR on that image is >= 50 dB
whether the topology (component count or Euler number, 8-connectivity) differs from exact.
fragility = fraction of those designs that change the topology.
Outputs <out>_per_image.csv, <out>_per_design.csv; summary on stdout.
"""
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter
from scipy.stats import spearmanr
from skimage.measure import euler_number, label

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "py"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import controls_ref as CR  # noqa: E402
import eal  # noqa: E402
import seg_ref as S  # noqa: E402
from controls_sweep import gauss_configs  # noqa: E402

CONTRASTS = (20, 40, 80, 160)
TEXTURES = (0, 4, 8, 16)
SEEDS = range(6)
N = 256


def make_image(c, a, seed):
    rng = np.random.default_rng(1000 * c + 10 * a + seed)
    yy, xx = np.mgrid[:N, :N]
    fg = np.zeros((N, N), bool)
    for _ in range(12):
        r = rng.uniform(10, 30)
        cy, cx = rng.uniform(0, N, 2)
        fg |= (yy - cy) ** 2 + (xx - cx) ** 2 <= r ** 2
    img = np.where(fg, 128 + c / 2, 128 - c / 2).astype(np.float64)
    if a > 0:
        tex = gaussian_filter(rng.normal(0, 1, (N, N)), 1.5)
        img += a * tex / tex.std()
    return np.clip(np.round(img), 0, 255).astype(np.uint8)


def topo(o):
    return int(label(o, connectivity=2).max()), int(euler_number(o, connectivity=2))


def run(args):
    c, a, seed = args
    img = make_image(c, a, seed)
    cfgs = gauss_configs()
    G0 = CR.gaussian(img)[0]
    t0, b0, o0 = S.pipeline(G0)
    c0, e0 = topo(o0)
    v = G0[S.VALID].astype(np.int64)
    rows = []
    for name, kw in cfgs.items():
        if name == "exact":
            continue
        G = CR.gaussian(img, **kw)[0]
        mse = float(np.mean((G[S.VALID].astype(np.float64) - G0[S.VALID]) ** 2))
        psnr = 10 * np.log10(255 ** 2 / mse) if mse > 0 else np.inf
        t, b, o = S.pipeline(G)
        cc, ee = topo(o)
        rows.append(dict(contrast=c, texture=a, seed=seed, config=name, psnr=psnr, dt=t - t0,
                         changed=int(cc != c0 or ee != e0)))
    D = pd.DataFrame(rows)
    hi = D[(D.psnr >= 50)]
    return dict(contrast=c, texture=a, seed=seed, t=t0, n_comp=c0, near_t=float((np.abs(v - t0) <= 1).mean()),
                n_hi=len(hi), fragility=float(hi.changed.mean()) if len(hi) else np.nan), rows


def main(out, workers=8):
    eal.call("mul8u_1JFF", np.array([1]), np.array([1]))   # build the shared library before forking
    jobs = [(c, a, s) for c in CONTRASTS for a in TEXTURES for s in SEEDS]
    with Pool(workers) as pool:
        res = pool.map(run, jobs)
    R = pd.DataFrame([r for r, _ in res])
    D = pd.DataFrame([x for _, rr in res for x in rr])
    R.to_csv(f"{out}_per_image.csv", index=False)
    D.to_csv(f"{out}_per_design.csv", index=False)
    pd.set_option("display.width", 200)
    print(f"{len(R)} synthetic images ({len(CONTRASTS)} contrasts x {len(TEXTURES)} textures x {len(SEEDS)} seeds); "
          f"designs with PSNR >= 50 dB per image: {R.n_hi.min()}-{R.n_hi.max()}")
    print("\nmean fragility (fraction of >= 50 dB designs that change the topology), rows = contrast, cols = texture")
    print(R.pivot_table(index="contrast", columns="texture", values="fragility", aggfunc="mean").round(3).to_string())
    print("\nmean near_t (%), rows = contrast, cols = texture")
    print((100 * R.pivot_table(index="contrast", columns="texture", values="near_t", aggfunc="mean")).round(3).to_string())
    print("\nmean exact component count")
    print(R.pivot_table(index="contrast", columns="texture", values="n_comp", aggfunc="mean").round(1).to_string())
    f = R.fragility.notna()
    for s in ("near_t", "contrast", "texture", "n_comp"):
        rho, p = spearmanr(R[s][f], R.fragility[f])
        print(f"Spearman(fragility, {s}) over {int(f.sum())} images = {rho:+.3f} (p = {p:.2g})")
    for cfg in ("trn2", "trn4", "rnd6", "trn8"):
        x = D[D.config == cfg]
        print(f"{cfg}: PSNR {x.psnr.replace(np.inf, np.nan).median():.1f} dB (median); topology changed on "
              f"{x.changed.mean():.2f} of images; by texture: "
              + ", ".join(f"a={a}: {x[x.texture == a].changed.mean():.2f}" for a in TEXTURES))


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 8)
