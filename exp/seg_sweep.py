"""Segmentation pipeline sweep (Otsu + binary morphology, decision-valued), PROPOSAL (py/seg_ref.py).

Usage: python seg_sweep.py <BSDS500 data dir> <out dir> [n_images=50] [workers=8] [n_boot=10000]

Pipeline per image (50 BSDS val images, clean grayscale, as the Sobel sweep):
  Gaussian (controls_ref) -> Otsu over the valid region -> p > t -> 3x3 opening.
Configs (one change at a time; the reference is the all-exact pipeline):
  g:<cfg>    every Gaussian config of exp/controls_sweep.py, with exact Otsu
  otsu_b<b>  Otsu on a b-bit histogram, b = 7, 6, 5, 4, with the exact Gaussian
  otsu_k<k>  Otsu variance compare with word length reduced by k (|n| >> k, d >> 2k), k = 2..16 step 2
Metrics per (config, image), all against the exact pipeline on the same image:
  field   : psnr_gauss = PSNR (peak 255) of the Gaussian output (valid region), what the designer
            of the smoother would report; psnr_out = PSNR (peak 255) of the final binary map
            (0/255), what a designer checking the pipeline output would report (on a binary map it
            is -10 log10 of the fraction of differing pixels)
  task    : threshold drift t - t_exact; misclassification before the opening; connected
            components of the opened map (8-connectivity) and their relative count error
            |C - C_exact| / max(C_exact, 1); Euler number (8-connectivity) error; Hausdorff distance
            between the opened maps
Acceptance rules (margins FIXED 2026-11-06 BEFORE any pipeline data were computed):
  PSNR rules: psnr_gauss >= 30 dB; psnr_out >= 30 dB (pooled over images)
  task rule : 95% bootstrap CI upper end of the mean relative component-count error < delta,
              delta = 0.01 (primary) and 0.02. Bootstrap: images resampled, 10,000, seed 12345.
Outputs <out>/seg_per_image.csv, seg_summary.csv; log on stdout.
"""
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import kendalltau
from skimage.io import imread
from skimage.measure import euler_number, label
from skimage.metrics import hausdorff_distance

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "py"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import arith_ref as A  # noqa: E402
import controls_ref as CR  # noqa: E402
import eal  # noqa: E402
import seg_ref as S  # noqa: E402
from controls_sweep import gauss_configs  # noqa: E402

SEED_BOOT = 12345
DELTAS = (0.01, 0.02)


def configs():
    c = {f"g:{k}": (v, 8, 0) for k, v in gauss_configs().items()}
    c.update({f"otsu_b{b}": ({}, b, 0) for b in (7, 6, 5, 4)})
    c.update({f"otsu_k{k}": ({}, 8, k) for k in range(2, 17, 2)})
    return c


def topo(o):
    return int(label(o, connectivity=2).max()), int(euler_number(o, connectivity=2))


def run_image(args):
    data, iid = args
    img = A.to_gray(imread(data / "images" / "val" / f"{iid}.jpg"))
    v = S.VALID
    cache = {}
    rows = []
    for name, (gkw, bits, k) in configs().items():
        key = tuple(sorted(gkw.items()))
        if key not in cache:
            cache[key] = CR.gaussian(img, **gkw)[0]
        G = cache[key]
        t, b, o = S.pipeline(G, bits, k)
        rows.append(dict(image=iid, config=name, G=G, t=t, b=b, o=o))
    ex = rows[0]
    assert ex["config"] == "g:exact"
    c_ex, e_ex = topo(ex["o"])
    out = []
    for r in rows:
        G, o = r["G"], r["o"]
        mse_g = float(np.mean((G[v].astype(np.float64) - ex["G"][v]) ** 2))
        diff = float(np.mean(o[v] != ex["o"][v]))
        c, e = topo(o)
        if np.array_equal(o, ex["o"]):
            hd = 0.0
        else:
            hd = float(hausdorff_distance(o, ex["o"]))
        out.append(dict(image=iid, config=r["config"], mse_gauss=mse_g, t=r["t"], dt=r["t"] - ex["t"],
                        misclass=float(np.mean(r["b"][v] != ex["b"][v])), diff_out=diff,
                        n_comp=c, n_comp_exact=c_ex, comp_err=abs(c - c_ex) / max(c_ex, 1),
                        euler=e, euler_err=abs(e - e_ex), topo_changed=int(c != c_ex or e != e_ex), hausdorff=hd))
    return out


def psnr(mse):
    return float(10 * np.log10(255 ** 2 / mse)) if mse > 0 else np.inf


def main(data, out, n=50, workers=8, nboot=10000):
    data, out = Path(data), Path(out)
    out.mkdir(parents=True, exist_ok=True)
    ids = sorted(p.stem for p in (data / "images" / "val").glob("*.jpg"))[:n]
    eal.call("mul8u_1JFF", np.array([1]), np.array([1]))   # build the shared library before forking
    with Pool(workers) as pool:
        res = pool.map(run_image, [(data, i) for i in ids])
    P = pd.DataFrame([r for rr in res for r in rr])
    P.to_csv(out / "seg_per_image.csv", index=False)
    idx = np.random.default_rng(SEED_BOOT).integers(0, len(ids), (nboot, len(ids)))
    rows = []
    for name, g in P.groupby("config", sort=False):
        g = g.set_index("image").loc[ids]
        ce = g.comp_err.to_numpy()
        b = ce[idx].mean(axis=1)
        rows.append(dict(config=name, psnr_gauss=psnr(g.mse_gauss.mean()), psnr_out=psnr(255 ** 2 * g.diff_out.mean()),
                         mean_abs_dt=g.dt.abs().mean(), max_abs_dt=int(g.dt.abs().max()), misclass=g.misclass.mean(),
                         comp_err=ce.mean(), comp_err_hi=float(np.percentile(b, 97.5)),
                         euler_err=g.euler_err.mean(), topo_changed_frac=g.topo_changed.mean(),
                         hausdorff_mean=g.hausdorff.replace(np.inf, np.nan).mean(),
                         hausdorff_inf=int(np.isinf(g.hausdorff).sum())))
    T = pd.DataFrame(rows)
    T.to_csv(out / "seg_summary.csv", index=False)
    pd.set_option("display.width", 250); pd.set_option("display.max_rows", 500)
    print(f"{len(ids)} BSDS val images; {nboot} bootstrap resamples (seed {SEED_BOOT}); "
          f"exact pipeline: mean {P[P.config == 'g:exact'].n_comp.mean():.1f} components per image")
    print(T.round(4).to_string(index=False))
    A_ = T[T.config != "g:exact"]
    for f in ("psnr_gauss", "psnr_out"):
        for q in ("comp_err", "mean_abs_dt", "euler_err", "topo_changed_frac"):
            ok = A_[f].replace(np.inf, 1e3)
            tau, p = kendalltau(ok, -A_[q])
            print(f"Kendall tau-b({f}, -{q}) over {len(A_)} configs: {tau:+.3f} (p = {p:.2g})")
    for f in ("psnr_gauss", "psnr_out"):
        acc = T[f] >= 30
        for d in DELTAS:
            ni = T.comp_err_hi < d
            print(f"{f} >= 30 dB accepts {int(acc.sum())}; non-inferior (delta {d}): {int(ni.sum())}; "
                  f"PSNR-accepted but not non-inferior: {int((acc & ~ni).sum())}; "
                  f"non-inferior but PSNR-rejected: {int((ni & ~acc).sum())}")


if __name__ == "__main__":
    a = sys.argv
    main(a[1], a[2], int(a[3]) if len(a) > 3 else 50, int(a[4]) if len(a) > 4 else 8, int(a[5]) if len(a) > 5 else 10000)
