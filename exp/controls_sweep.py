"""Sweep of the two field-valued CONTROL operators (Gaussian, 8x8 DCT) over their approximation axes,
on the same 50 BSDS val images as the Sobel sweep. PROPOSAL (py/controls_ref.py).

Usage: python controls_sweep.py <BSDS500 data dir> <out dir> [n_images=50] [workers=8] [n_boot=10000]

Configs (one change at a time):
  Gaussian: exact; CSD 1, 2 digits; trn/rnd k = 1..8 on the horizontal sum h; every 8x8 unsigned
            multiplier (slot m8u, the pixel x tap products); every 16-bit unsigned adder (slot u16,
            the horizontal adder tree)
  DCT:      exact; CSD 1, 2, 3 digits; floor instead of rounding at the intermediate (trn, k = 0);
            trn/rnd with k = 1..6 extra intermediate bits dropped; every 8x8 signed multiplier
            (slot m8s, the row-pass products). Plus 'float' (scipy dctn, orthonormal) as context only.
Metrics per (config, image):
  field  : PSNR (peak 255), SSIM, mean error of the operator output against the exact design's
           output on the same input. DCT: on the coefficients, with peak 255: by Parseval the
           coefficient MSE equals the MSE of the image reconstructed without quantisation.
  task   : Gaussian: denoising of the image with N(0, 10^2) noise (seed = image id): PSNR and SSIM of
           the output against the clean image, valid region. DCT: JPEG-style rate-distortion
           (controls_ref.rd_point) at Q = 10, 20, ..., 90, 95: bits per pixel and reconstruction PSNR.
Acceptance rules (margins FIXED 2026-11-06 BEFORE any control data were computed):
  PSNR rule : field PSNR (pooled over images) >= 30 dB
  task rule : Gaussian: 95% bootstrap CI lower end of mean[PSNR_dn(config) - PSNR_dn(exact)] > -delta,
              delta = 0.1 dB (primary) and 0.25 dB.
              DCT: 95% bootstrap CI upper end of BD-rate(config vs exact) < +delta, delta = 1% (primary)
              and 2%; BD-rate from the dataset curves (mean bpp, PSNR of the mean MSE per Q).
  Bootstrap: resample images with replacement, 10,000 resamples, seed 12345 (as the Sobel sweep).
  BD-rate is undefined (+inf, so never non-inferior) when the PSNR ranges of the two curves overlap
  by less than half of exact's range (controls_ref.MIN_OVERLAP). This guard was added after a
  2-image smoke test showed exploding extrapolations; the margins were not changed.
Outputs: <out>/gauss_per_image.csv, gauss_summary.csv, dct_per_image.csv (one row per config, image,
Q), dct_summary.csv, and the log on stdout.
"""
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.fft import dctn
from scipy.stats import kendalltau
from skimage.io import imread
from skimage.metrics import structural_similarity

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "py"))
import arith_ref as A  # noqa: E402
import controls_ref as CR  # noqa: E402
import eal  # noqa: E402

QS = [10, 20, 30, 40, 50, 60, 70, 80, 90, 95]
SIGMA_N = 10.0
SEED_BOOT = 12345
D_GAUSS = (0.1, 0.25)
D_DCT = (1.0, 2.0)


def circuits(slot):
    return sorted(n for n, c in eal.circuits().items() if c["slot"] == slot)


def gauss_configs():
    c = {"exact": {}}
    c.update({f"csd{n}": dict(csd=n) for n in (1, 2)})
    c.update({f"{m}{k}": dict(mode=m, k=k) for m in ("trn", "rnd") for k in range(1, 9)})
    c.update({f"m8u={n}": dict(mult=n) for n in circuits("m8u")})
    c.update({f"u16={n}": dict(adder=n) for n in circuits("u16")})
    return c


def dct_configs():
    c = {"exact": {}}
    c.update({f"csd{n}": dict(csd=n) for n in (1, 2, 3)})
    c["trn0"] = dict(mode="trn", k=0)
    c.update({f"{m}{k}": dict(mode=m, k=k) for m in ("trn", "rnd") for k in range(1, 7)})
    c.update({f"m8s={n}": dict(mult=n) for n in circuits("m8s")})
    return c


def field(ref, out):
    e = out.astype(np.float64) - ref
    mse = float(np.mean(e ** 2))
    return mse, float(e.mean())


def run_image(args):
    data, iid = args
    clean = A.to_gray(imread(data / "images" / "val" / f"{iid}.jpg"))
    rng = np.random.default_rng(int(iid))
    noisy = np.clip(np.round(clean + rng.normal(0.0, SIGMA_N, clean.shape)), 0, 255).astype(np.uint8)
    v = CR.VALID_G
    g_rows = []
    ex_noisy, _ = CR.gaussian(noisy)
    ex_clean, _ = CR.gaussian(clean)
    for name, kw in gauss_configs().items():
        o, info = CR.gaussian(noisy, **kw)
        oc, _ = CR.gaussian(clean, **kw)
        mse, bias = field(ex_noisy[v], o[v])
        mse_c, bias_c = field(ex_clean[v], oc[v])
        dn = float(np.mean((o[v].astype(np.float64) - clean[v]) ** 2))
        g_rows.append(dict(image=iid, config=name, mse_field=mse, bias_field=bias, mse_field_clean=mse_c,
                           bias_field_clean=bias_c,
                           ssim_field=structural_similarity(ex_noisy[v], o[v], data_range=255),
                           mse_dn=dn, ssim_dn=structural_similarity(clean[v], o[v], data_range=255),
                           clipped=info["clipped"]))
    d_rows = []
    Zex, _ = CR.dct8(clean)
    cfg = dict(dct_configs())
    cfg["float"] = None
    for name, kw in cfg.items():
        if kw is None:
            Z = dctn(CR.blocks(clean).astype(np.float64), axes=(1, 2), norm="ortho")
            Zr = np.round(Z).astype(np.int64)   # integer coefficients for the quantiser
        else:
            Zr, _ = CR.dct8(clean, **kw)
        mse, bias = field(Zex, Zr)
        for Q in QS:
            bpp, ps = CR.rd_point(clean, Zr, Q)
            d_rows.append(dict(image=iid, config=name, Q=Q, bpp=bpp, psnr_rec=ps,
                               mse_rec=255 ** 2 / 10 ** (ps / 10), mse_field=mse, bias_field=bias))
    return g_rows, d_rows


def psnr(mse):
    return np.where(mse > 0, 10 * np.log10(255 ** 2 / np.maximum(mse, 1e-300)), np.inf)


def boot_idx(n, nboot):
    return np.random.default_rng(SEED_BOOT).integers(0, n, (nboot, n))


def gauss_summary(G, nboot):
    imgs = sorted(G.image.unique())
    ex = G[G.config == "exact"].set_index("image")
    idx = boot_idx(len(imgs), nboot)
    rows = []
    for name, g in G.groupby("config", sort=False):
        g = g.set_index("image").loc[imgs]
        d = (psnr(g.mse_dn.to_numpy()) - psnr(ex.loc[imgs].mse_dn.to_numpy()))
        b = d[idx].mean(axis=1)
        rows.append(dict(config=name, psnr_field=float(psnr(np.array([g.mse_field.mean()]))[0]),
                         psnr_field_clean=float(psnr(np.array([g.mse_field_clean.mean()]))[0]),
                         ssim_field=g.ssim_field.mean(), bias_field=g.bias_field.mean(),
                         psnr_dn=float(psnr(np.array([g.mse_dn.mean()]))[0]), ssim_dn=g.ssim_dn.mean(),
                         dpsnr_dn=float(d.mean()), dpsnr_dn_lo=float(np.percentile(b, 2.5)),
                         dpsnr_dn_hi=float(np.percentile(b, 97.5)), dn_wins=int((d > 0).sum()),
                         dn_losses=int((d < 0).sum()), clipped_px=int(g.clipped.sum())))
    return pd.DataFrame(rows)


def curve(D, cfg, imgs):
    """dataset curve per Q: mean bpp and PSNR of the mean MSE, for the image list (with repeats)"""
    x = D[D.config == cfg].set_index(["image", "Q"])
    r = np.array([x.loc[[(i, q) for i in imgs], "bpp"].mean() for q in QS])
    p = np.array([psnr(np.array([x.loc[[(i, q) for i in imgs], "mse_rec"].mean()]))[0] for q in QS])
    return r, p


def dct_summary(D, nboot):
    imgs = sorted(D.image.unique())
    n = len(imgs)
    # arrays [config, image, Q] for fast bootstrap
    cfgs = list(dict.fromkeys(D.config))
    B = D.set_index(["config", "image", "Q"]).sort_index()
    bpp = np.array([[[B.loc[(c, i, q), "bpp"] for q in QS] for i in imgs] for c in cfgs])
    mse = np.array([[[B.loc[(c, i, q), "mse_rec"] for q in QS] for i in imgs] for c in cfgs])
    e = cfgs.index("exact")
    idx = boot_idx(n, nboot)
    rows = []
    for ci, c in enumerate(cfgs):
        r1, p1 = bpp[e].mean(0), psnr(mse[e].mean(0))
        r2, p2 = bpp[ci].mean(0), psnr(mse[ci].mean(0))
        bd = CR.bd_rate(r1, p1, r2, p2) if c != "exact" else 0.0
        bdp = CR.bd_psnr(r1, p1, r2, p2) if c != "exact" else 0.0
        if c == "exact":
            lo = hi = 0.0
        else:
            bb = np.array([CR.bd_rate(bpp[e][s].mean(0), psnr(mse[e][s].mean(0)), bpp[ci][s].mean(0),
                                      psnr(mse[ci][s].mean(0))) for s in idx])
            lo, hi = float(np.percentile(bb, 2.5)), float(np.percentile(bb, 97.5))
        per_img = [CR.bd_rate(bpp[e][i], psnr(mse[e][i]), bpp[ci][i], psnr(mse[ci][i])) for i in range(n)] \
            if c != "exact" else [0.0] * n
        f = D[(D.config == c) & (D.Q == QS[0])]
        q50, q90 = QS.index(50), QS.index(90)
        rows.append(dict(config=c, psnr_field=float(psnr(np.array([f.mse_field.mean()]))[0]),
                         bias_field=f.bias_field.mean(), bd_rate=bd, bd_rate_lo=lo, bd_rate_hi=hi, bd_psnr=bdp,
                         bd_worse_images=int((np.array(per_img) > 0).sum()),
                         dbpp_q50=float(r2[q50] - r1[q50]), dpsnr_q50=float(p2[q50] - p1[q50]),
                         dbpp_q90=float(r2[q90] - r1[q90]), dpsnr_q90=float(p2[q90] - p1[q90]),
                         bpp_q50=float(r2[q50]), psnr_rec_q50=float(p2[q50])))
    return pd.DataFrame(rows)


def main(data, out, n=50, workers=8, nboot=10000):
    data, out = Path(data), Path(out)
    out.mkdir(parents=True, exist_ok=True)
    ids = sorted(p.stem for p in (data / "images" / "val").glob("*.jpg"))[:n]
    eal.call("mul8u_1JFF", np.array([1]), np.array([1]))   # build the shared library once, before forking
    with Pool(workers) as pool:
        res = pool.map(run_image, [(data, i) for i in ids])
    G = pd.DataFrame([r for g, _ in res for r in g])
    D = pd.DataFrame([r for _, d in res for r in d])
    G.to_csv(out / "gauss_per_image.csv", index=False)
    D.to_csv(out / "dct_per_image.csv", index=False)
    pd.set_option("display.width", 250); pd.set_option("display.max_rows", 500)
    print(f"{len(ids)} BSDS val images; noise sigma {SIGMA_N}; {nboot} bootstrap resamples (seed {SEED_BOOT})")

    S = gauss_summary(G, nboot)
    S.to_csv(out / "gauss_summary.csv", index=False)
    print("\n=== Gaussian ===")
    print(S.round(4).to_string(index=False))
    A_ = S[S.config != "exact"]
    for col in ("dpsnr_dn", "ssim_dn"):
        t, p = kendalltau(A_.psnr_field, A_[col])
        print(f"Kendall tau-b(field PSNR, {col}) over {len(A_)} configs: {t:+.3f} (p = {p:.2g})")
    print(f"PSNR >= 30 dB accepts {int((S.psnr_field >= 30).sum())} of {len(S)}")
    for dl in D_GAUSS:
        ni = S.dpsnr_dn_lo > -dl
        print(f"non-inferior (delta {dl} dB): {int(ni.sum())}; PSNR-accepted but not non-inferior: "
              f"{int(((S.psnr_field >= 30) & ~ni).sum())}; non-inferior but PSNR-rejected: {int((ni & (S.psnr_field < 30)).sum())}")

    T = dct_summary(D, nboot)
    T.to_csv(out / "dct_summary.csv", index=False)
    print("\n=== DCT ===")
    print(T.round(4).to_string(index=False))
    B_ = T[~T.config.isin(["exact", "float"])]
    t, p = kendalltau(B_.psnr_field, -B_.bd_rate)
    print(f"Kendall tau-b(field PSNR, -BD-rate) over {len(B_)} configs: {t:+.3f} (p = {p:.2g})")
    H = T[T.config != "float"]
    print(f"PSNR >= 30 dB accepts {int((H.psnr_field >= 30).sum())} of {len(H)}")
    for dl in D_DCT:
        ni = H.bd_rate_hi < dl
        print(f"non-inferior (BD-rate delta {dl}%): {int(ni.sum())}; PSNR-accepted but not non-inferior: "
              f"{int(((H.psnr_field >= 30) & ~ni).sum())}; non-inferior but PSNR-rejected: {int((ni & (H.psnr_field < 30)).sum())}")


if __name__ == "__main__":
    a = sys.argv
    main(a[1], a[2], int(a[3]) if len(a) > 3 else 50, int(a[4]) if len(a) > 4 else 8, int(a[5]) if len(a) > 5 else 10000)
