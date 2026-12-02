"""Objective 3: which approximation mechanism drives the disagreement between PSNR and the task
metric, and which property of the error distribution explains it. Hypotheses H1-H3 were written
before this script was run (report/10-working-notes.md, 2026-11-06).

Usage: python mechanism.py <BSDS500 data dir> <out dir> [n_images=50] [workers=8]

Part 1, Sobel (raw and smoothed input; the 101 distinct designs of each sweep):
  For every design, image and interior pixel, e = M - M_exact (bit-exact arith_ref.sobel, the same
  50 val images, config names and pre-filter as exp/export_sweep.py). Per design:
    bias = mean e; std = sqrt(mean over images of (MSE_i - bias_i^2)) (within-image spread);
    rate = fraction of pixels with e != 0; p99 = 99th percentile of |e|; flips = fraction of pixels
    whose decision at T0 changes (T0 = 300 raw, 200 smoothed, as the sweeps).
  Checks: the per-image MSE, bias and flip fraction averaged over images must equal the sweep
  summaries (mse_mean, bias_mean, flipT0_mean), so the error statistics belong to the same maps.
  Tests (Spearman over the designs, exact excluded):
    H1  drop-in F(T0) change: signed bias against PSNR
    H2  re-tuned ODS change: -std against bias and against PSNR
    H3  FOM vs exact at T0: PSNR
  Disagreement per mechanism class: residual of the task change after an increasing isotonic fit on
  PSNR (scipy.optimize.isotonic_regression), mean and mean absolute value per class.
Part 2, Harris and the Gaussian control (summaries only): the same isotonic residual per class.
"""
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import isotonic_regression
from scipy.stats import spearmanr
from skimage.io import imread

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "py"))
sys.path.insert(0, str(HERE))
import arith_ref as A  # noqa: E402
import eal  # noqa: E402
from export_maps import smooth  # noqa: E402
from export_sweep import parse  # noqa: E402

W = HERE.parent
T0 = {"raw": 300, "smooth": 200}
SUMMARY = {"raw": W / "results/sweep/sweep_summary.csv", "smooth": W / "results/sweep_smooth/sweep_summary.csv"}
EMAX = 8192


def designs(pre):
    S = pd.read_csv(SUMMARY[pre])
    return S[S.identical_to.isna()].reset_index(drop=True)


def per_image(args):
    data, iid, pre, cfgs = args
    gray = A.to_gray(imread(data / "images" / "val" / f"{iid}.jpg"))
    if pre == "smooth":
        gray = smooth(gray)
    M0 = A.sobel(gray, 0)["mag"][1:-1, 1:-1].astype(np.int64)
    rows, hists = [], {}
    for c in cfgs:
        P = parse(c)
        M = A.sobel(gray, 0, point=P["point"], mode=P["mode"], k=P["k"], adders=P["adders"] or None)["mag"]
        e = M[1:-1, 1:-1].astype(np.int64) - M0
        hists[c] = np.bincount(np.abs(e).ravel(), minlength=EMAX)[:EMAX]
        rows.append(dict(image=iid, config=c, n=e.size, sum_e=int(e.sum()), mse=float(np.mean(e.astype(float) ** 2)),
                         bias=float(e.mean()), nonzero=int((e != 0).sum()),
                         flips=float(np.mean((M[1:-1, 1:-1] >= T0[pre]) != (M0 >= T0[pre])))))
    return rows, hists


def spear(x, y):
    r, p = spearmanr(x, y)
    return f"{r:+.3f} (p = {p:.1g})"


def mech_class(c):
    if c == "exact":
        return "exact"
    if c.startswith("exact+"):
        return c.split("+")[1].split("=")[0].replace("u12g", "u12")
    if "+" in c:
        return "multi-slot"
    return c[:5]          # M-trn, M-rnd, G-trn, G-rnd


def iso_resid(psnr, task):
    """Residual of task after an increasing isotonic fit on psnr (ties in psnr pooled by order)."""
    o = np.argsort(psnr, kind="stable")
    fit = np.empty(len(task))
    fit[o] = isotonic_regression(np.asarray(task)[o], increasing=True).x
    return np.asarray(task) - fit


def class_table(D, cls, psnr, task, label):
    D = D.assign(resid=iso_resid(D[psnr].to_numpy(), D[task].to_numpy()))
    g = D.groupby(cls).agg(n=(task, "size"), psnr_min=(psnr, "min"), psnr_max=(psnr, "max"),
                           task_mean=(task, "mean"), resid_mean=("resid", "mean"),
                           resid_absmean=("resid", lambda r: np.abs(r).mean()))
    # does PSNR rank the designs within one mechanism? (classes with >= 5 designs)
    g["rho_within"] = [spearmanr(d[psnr], d[task])[0] if len(d) >= 5 else np.nan for _, d in D.groupby(cls)]
    print(f"\n  disagreement by mechanism ({label}; residual of {task} after an isotonic fit on {psnr}):")
    print("  " + g.sort_values("resid_absmean", ascending=False).to_string(float_format=lambda v: f"{v:.4g}")
          .replace("\n", "\n  "))
    return D


def sobel_part(data, out, n, workers):
    ids = sorted(p.stem for p in (data / "images" / "val").glob("*.jpg"))[:n]
    eal.call("add8u_0FP", np.array([1]), np.array([1]))      # build the shared library before forking
    allD = []
    for pre in ("raw", "smooth"):
        S = designs(pre)
        cfgs = list(S.config)
        rows, H = [], {c: np.zeros(EMAX, np.int64) for c in cfgs}
        with Pool(workers) as pool:
            for k, (r, h) in enumerate(pool.imap(per_image, [(data, i, pre, cfgs) for i in ids]), 1):
                rows += r
                for c in cfgs:
                    H[c] += h[c]
                print(f"  {pre}: image {k}/{len(ids)}", flush=True)
        R = pd.DataFrame(rows)
        R["var"] = R.mse - R.bias ** 2
        G = R.groupby("config").agg(mse_mean=("mse", "mean"), bias_mean=("bias", "mean"), flipT0=("flips", "mean"),
                                    var_mean=("var", "mean"), nonzero=("nonzero", "sum"), npx=("n", "sum"),
                                    sum_e=("sum_e", "sum")).reset_index()
        G["std"] = np.sqrt(G.var_mean)
        G["rate"] = G.nonzero / G.npx
        G["bias_pooled"] = G.sum_e / G.npx
        cdf = {c: np.cumsum(H[c]) / H[c].sum() for c in cfgs}
        G["p99"] = [int(np.searchsorted(cdf[c], 0.99)) for c in G.config]
        G["emax"] = [int(np.nonzero(H[c])[0].max()) for c in G.config]
        D = S.merge(G, on="config", validate="one_to_one", suffixes=("", "_re"))
        for a, b in (("mse_mean", "mse_mean_re"), ("bias_mean", "bias_mean_re"), ("flipT0_mean", "flipT0")):
            dev = np.abs(D[a] - D[b]).max()
            print(f"  check {pre}: max |{a} (sweep) - recomputed| = {dev:.3g}")
            assert dev < 1e-9, (pre, a)
        D["pre"], D["cls"] = pre, D.config.map(mech_class)
        allD.append(D)
        X = D[D.config != "exact"]
        print(f"\n=== Sobel, {pre} input: {len(X)} designs (exact excluded); T0 = {T0[pre]} ===")
        print(f"  H1 drop-in F(T0) - exact vs  signed bias: {spear(X.bias_mean, X.FT0_minus_exact)};"
              f"  PSNR: {spear(X.psnr255_pooled, X.FT0_minus_exact)};  -flips: {spear(-X.flipT0, X.FT0_minus_exact)}")
        # added after H1 failed (post hoc): T0 is the F-maximising threshold of the exact design, so a
        # threshold shift of either sign lowers F; the magnitude of the bias, not its sign, should matter
        print(f"     post hoc: drop-in F(T0) change vs -|bias|: {spear(-X.bias_mean.abs(), X.FT0_minus_exact)};"
              f"  -std: {spear(-X['std'], X.FT0_minus_exact)}")
        print(f"  H2 re-tuned ODS - exact vs   -std: {spear(-X['std'], X.ods_minus_exact)};"
              f"  signed bias: {spear(X.bias_mean, X.ods_minus_exact)};  |bias|: {spear(-X.bias_mean.abs(), X.ods_minus_exact)};"
              f"  PSNR: {spear(X.psnr255_pooled, X.ods_minus_exact)}")
        print(f"     other error statistics vs ODS change:  -rate: {spear(-X.rate, X.ods_minus_exact)};"
              f"  -p99: {spear(-X.p99, X.ods_minus_exact)};  -flips: {spear(-X.flipT0, X.ods_minus_exact)}")
        print(f"  H3 FOM vs exact at T0 vs  PSNR: {spear(X.psnr255_pooled, X.fomT0_mean)};"
              f"  -flips: {spear(-X.flipT0, X.fomT0_mean)};  -std: {spear(-X['std'], X.fomT0_mean)}")
        print(f"  share of MSE from bias^2 (median over designs): {np.median(X.bias_mean ** 2 / X.mse_mean):.3f}; "
              f"designs with bias^2 > half the MSE: {int((X.bias_mean ** 2 > X.mse_mean / 2).sum())}")
        X = class_table(X, "cls", "psnr255_pooled", "FT0_minus_exact", f"{pre}, drop-in")
        X = class_table(X, "cls", "psnr255_pooled", "ods_minus_exact", f"{pre}, re-tuned")
        cols = ["config", "cls", "psnr255_pooled", "bias_mean", "std", "rate", "p99", "emax", "flipT0",
                "ods_minus_exact", "FT0_minus_exact", "fomT0_mean"]
        print("\n  per class: error statistics (ranges over designs)")
        print("  " + X.groupby("cls").agg(bias_lo=("bias_mean", "min"), bias_hi=("bias_mean", "max"),
                                          std_lo=("std", "min"), std_hi=("std", "max"), rate_lo=("rate", "min"),
                                          rate_hi=("rate", "max"), p99_hi=("p99", "max"))
              .to_string(float_format=lambda v: f"{v:.3g}").replace("\n", "\n  "))
        D[cols + ["pre"]].to_csv(out / f"sobel_{pre}_designs.csv", index=False)


def other_part():
    Hs = pd.read_csv(W / "results/harris/harris_summary.csv")
    Hs["cls"] = Hs.config.map(lambda c: "shift" if c.startswith("shift") else "k-csd" if c.endswith("csd")
                              else c.split("=")[0])
    X = Hs[Hs.config != "exact"]
    print(f"\n=== Harris: {len(X)} designs ===")
    print(f"  repeatability change vs PSNR of R: {spear(X.psnr_R_pooled, X.rep_minus_exact)};"
          f"  vs product bias (multiplier designs, {int(X.prod_bias.notna().sum())}): "
          f"{spear(X.prod_bias[X.prod_bias.notna()], X.rep_minus_exact[X.prod_bias.notna()])}")
    class_table(X, "cls", "psnr_R_pooled", "rep_minus_exact", "Harris")
    Gs = pd.read_csv(W / "results/controls/gauss_summary.csv")
    Gs["cls"] = Gs.config.map(lambda c: c.split("=")[0] if "=" in c else c[:3])
    X = Gs[np.isfinite(Gs.psnr_field)]
    print(f"\n=== Gaussian control: {len(X)} designs with finite PSNR ===")
    print(f"  denoising change vs PSNR: {spear(X.psnr_field, X.dpsnr_dn)};  vs signed bias: {spear(X.bias_field, X.dpsnr_dn)}")
    class_table(X, "cls", "psnr_field", "dpsnr_dn", "Gaussian smoother")


def main(data, out, n=50, workers=8):
    out = Path(out); out.mkdir(parents=True, exist_ok=True)
    pd.set_option("display.width", 220)
    sobel_part(Path(data), out, n, workers)
    other_part()


if __name__ == "__main__":
    a = sys.argv
    main(a[1], a[2], int(a[3]) if len(a) > 3 else 50, int(a[4]) if len(a) > 4 else 8)
