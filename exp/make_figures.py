"""Paper figures from the result tables (PDF + PNG into <out dir>). Every number drawn comes from
the CSVs named below; Kendall tau values are recomputed here over exactly the plotted points and
printed, so the log is the source for any number quoted from a figure.

Usage: python make_figures.py <work dir> <out dir>
Figures:
  fig1_sobel_pareto   Sobel (raw input): cost (post-route LUT; SAIF dynamic power) against ODS F,
                      colour = PSNR >= 30 dB verdict, fill = non-inferiority verdict (delta 0.005),
                      exact, the PSNR pick and the task picks labelled. results/sweep/pareto_table.csv
  fig2_ranking        PSNR of the operator output against the task change vs exact, one panel per
                      operator, Kendall tau-b over the plotted (finite-PSNR) designs.
                      results/sweep, results/harris, results/controls, results/seg
  fig3_two_uses       the 85 Gaussian circuits: field PSNR against (a) denoising change (smoother)
                      and (b) fraction of images whose topology changes (segmentation front end).
                      results/controls/gauss_summary.csv, results/seg/seg_summary.csv
  fig4_rq4            per image: near-threshold pixel mass against fragility. results/seg/rq4_per_image.csv
  fig5_controls_pareto_<view>  post-route LUTs against task quality: (a) Gaussian as a smoother,
                      (b) Gaussian as a segmentation front end, (c) DCT; encoding as fig1; one figure
                      per cost view (default, fabric). results/pareto_controls/<view>/
Palette: reference categorical slots 1-2 (#2a78d6, #eb6834), validated with the dataviz validator
(light, all pairs: PASS). Text in neutral inks; exact in black.
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.stats import kendalltau, spearmanr  # noqa: E402

BLUE, ORANGE, INK, INK2, GRID = "#2a78d6", "#eb6834", "#0b0b0b", "#52514e", "#e4e3df"
plt.rcParams.update({"font.size": 8, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
                     "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
                     "legend.frameon": False, "figure.dpi": 150, "savefig.bbox": "tight", "pdf.fonttype": 42})


def save(fig, out, name):
    for ext in ("pdf", "png"):
        fig.savefig(out / f"{name}.{ext}")
    plt.close(fig)
    print(f"wrote {name}.pdf/.png")


def front_line(ax, d, x, y):
    s = d.sort_values([x, y], ascending=[True, False])
    xs, ys, best = [], [], -np.inf
    for _, r in s.iterrows():
        if r[y] > best:
            xs.append(r[x]); ys.append(r[y]); best = r[y]
    ax.step(xs, ys, where="post", color=INK2, lw=0.8, zorder=1, label="cost/ODS front")


def fig1(W, out):
    D = pd.read_csv(W / "results/sweep/pareto_table.csv")
    D = D[D.identical_to.isna()]                     # distinct maps only
    acc, ni = D.psnr >= 30, D.ci95_lo > -0.005
    ex = D[D.config == "exact"].iloc[0]
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.9), sharey=True)
    for ax, (cost, lab) in zip(axes, (("LUT_post", "Post-route LUTs (10 ns)"), ("dyn_mW", "Dynamic power at 100 MHz (mW)"))):
        front_line(ax, D, cost, "ods_F")
        for m, col, name in ((acc, BLUE, "PSNR ≥ 30 dB (accepted)"), (~acc, ORANGE, "PSNR < 30 dB (rejected)")):
            for fill, sub in ((True, m & ni), (False, m & ~ni)):
                d = D[sub & (D.config != "exact")]
                if d.empty:      # e.g. no PSNR-accepted design is inferior: no legend entry either
                    continue
                ax.scatter(d[cost], d.ods_F, s=16, facecolors=col if fill else "none", edgecolors=col, lw=0.9,
                           zorder=3, label=f"{name}, {'non-inferior' if fill else 'inferior'}")
        ax.scatter([ex[cost]], [ex.ods_F], marker="*", s=90, color=INK, zorder=4, label="exact")
        picks = {"PSNR pick": D[acc].sort_values([cost, "LUT_post", "FF_post", "config"]).iloc[0],
                 "task pick": D[ni].sort_values([cost, "LUT_post", "FF_post", "config"]).iloc[0]}
        for k, (lab2, r) in enumerate(picks.items()):
            name = r.config.replace("exact+", "").split("=")[-1]
            ax.annotate(f"{lab2}\n{name}", (r[cost], r.ods_F), xytext=(14, -26 if k == 0 else 12),
                        textcoords="offset points", fontsize=7, color=INK,
                        arrowprops=dict(arrowstyle="-", color=INK2, lw=0.6))
        ax.set_xlabel(lab)
        lo = max(D.ods_F.min(), 0.47)
        ax.set_ylim(lo, D.ods_F.max() + 0.003)
        vis = D[D.ods_F >= lo]
        span = vis[cost].max() - vis[cost].min()
        ax.set_xlim(vis[cost].min() - 0.06 * span, vis[cost].max() + 0.04 * span)
        n_out = int((D.ods_F < lo).sum())
        hid = D[D.ods_F < lo]
        ax.text(0.98, 0.03, f"not shown: {n_out} designs with ODS F < {lo:.2f}\n({cost.split('_')[0]} "
                f"{hid[cost].min():.4g}–{hid[cost].max():.4g})", transform=ax.transAxes, ha="right", fontsize=6,
                color=INK2)
        print(f"fig1 {cost}: {n_out} designs below ODS F {lo:.3f} not shown; PSNR pick {picks['PSNR pick'].config}, "
              f"task pick {picks['task pick'].config}")
    axes[0].set_ylabel("BSDS ODS F (human labels)")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=3, fontsize=7, bbox_to_anchor=(0.5, 1.13))
    save(fig, out, "fig1_sobel_pareto")


def fig2(W, out):
    panels = []
    S = pd.read_csv(W / "results/sweep/pareto_table.csv")
    S = S[S.identical_to.isna() & (S.config != "exact")]
    panels.append(("Sobel + threshold\n(BSDS, human labels)", S.psnr, S.ods_minus_exact, "Δ ODS F"))
    Hh = pd.read_csv(W / "results/harris/pareto_table.csv")
    Hh = Hh[Hh.config != "exact"]
    panels.append(("Harris\n(Oxford, repeatability)", Hh.psnr, Hh.rep_minus_exact, "Δ repeatability"))
    G = pd.read_csv(W / "results/controls/gauss_summary.csv")
    G = G[G.config != "exact"]
    panels.append(("Gaussian, control\n(denoising)", G.psnr_field, G.dpsnr_dn, "Δ PSNR vs clean (dB)"))
    T = pd.read_csv(W / "results/controls/dct_summary.csv")
    T = T[~T.config.isin(["exact", "float"])]
    panels.append(("8×8 DCT, control\n(JPEG Q = 50)", T.psnr_field, T.dpsnr_q50, "Δ reconstruction PSNR (dB)"))
    Sg = pd.read_csv(W / "results/seg/seg_summary.csv")
    Sg = Sg[Sg.config != "g:exact"]
    panels.append(("Gaussian → Otsu → opening\n(topology)", Sg.psnr_gauss, -Sg.topo_changed_frac,
                   "− fraction of images\nwith topology change"))
    fig, axes = plt.subplots(1, 5, figsize=(7.2, 2.2))
    for ax, (title, x, y, ylab) in zip(axes, panels):
        f = np.isfinite(x) & np.isfinite(y)
        tau, p = kendalltau(x[f], y[f])
        ax.scatter(x[f], y[f], s=9, color=BLUE, lw=0, alpha=0.85)
        ax.axhline(0, color=INK2, lw=0.6)
        ax.set_title(f"{title}\nτ = {tau:+.2f} (n = {int(f.sum())})", fontsize=7, color=INK)
        ax.set_xlabel("PSNR of output (dB)", fontsize=7)
        ax.set_ylabel(ylab, fontsize=7)
        ax.tick_params(labelsize=6)
        print(f"fig2 {title.splitlines()[0]}: tau {tau:+.3f} p {p:.2g} n {int(f.sum())} "
              f"(excluded non-finite: {int((~f).sum())})")
    fig.tight_layout(w_pad=0.6)
    save(fig, out, "fig2_ranking")


def fig3(W, out):
    G = pd.read_csv(W / "results/controls/gauss_summary.csv")
    Sg = pd.read_csv(W / "results/seg/seg_summary.csv")
    Sg = Sg[Sg.config.str.startswith("g:")].assign(config=lambda d: d.config.str[2:])
    D = G.merge(Sg, on="config", validate="one_to_one")
    D = D[np.isfinite(D.psnr_gauss)]
    ok_s = D.dpsnr_dn_lo > -0.1
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.6), sharex=True)
    for ax, (col, lab) in zip(axes, (("dpsnr_dn", "(a) as a smoother:\nΔ denoising PSNR (dB)"),
                                     ("topo_changed_frac", "(b) as a segmentation front end:\nfraction of images with topology change"))):
        for m, c, name in ((ok_s, BLUE, "non-inferior as a smoother (δ 0.1 dB)"), (~ok_s, ORANGE, "inferior as a smoother")):
            ax.scatter(D.psnr_gauss[m], D[col][m], s=12, color=c, lw=0, alpha=0.9, label=name)
        ax.set_ylabel(lab)
        ax.set_xlabel("PSNR of the Gaussian output vs exact (dB)")
    axes[0].set_ylim(-0.5, 0.05)
    n_clip = int((D.dpsnr_dn < -0.5).sum())
    axes[0].text(0.02, 0.04, f"{n_clip} designs below −0.5 dB not shown", transform=axes[0].transAxes, fontsize=6, color=INK2)
    axes[1].legend(fontsize=7, loc="lower left")
    fig.tight_layout()
    print(f"fig3: {len(D)} circuits with finite PSNR; {n_clip} below -0.5 dB clipped in (a)")
    save(fig, out, "fig3_two_uses")


def fig4(W, out):
    R = pd.read_csv(W / "results/seg/rq4_per_image.csv")
    rho, p = spearmanr(R.near_t, R.fragility)
    fig, ax = plt.subplots(figsize=(3.4, 2.5))
    ax.scatter(100 * R.near_t, R.fragility, s=14, color=BLUE, lw=0)
    ax.set_xlabel("Pixels within ±1 of the Otsu threshold (%)")
    ax.set_ylabel("Fraction of ≥ 50 dB designs\nthat change the topology")
    ax.set_title(f"Per image (n = {len(R)}): Spearman ρ = {rho:+.2f}", fontsize=8, color=INK)
    print(f"fig4: Spearman {rho:+.3f} p {p:.2g}")
    save(fig, out, "fig4_rq4")


def fig5(W, out, view):
    """Cost against task quality for the Gaussian (two uses) and the DCT, one cost view
    (results/pareto_controls/<view>/*.csv from exp/pareto_controls.py; rule0 = PSNR >= 30 dB, rule1 =
    the primary non-inferiority rule). Designs beyond the y range are drawn on the edge as triangles."""
    P = W / "results/pareto_controls" / view
    panels = [("gaussian_as_a_smoother.csv", "dpsnr_dn", False, (-2.0, 0.15),
               "(a) Gaussian as a smoother:\nΔ denoising PSNR (dB)"),
              ("gaussian_as_a_segmentation_front_end.csv", "comp_err", True, (0.5, -0.01),
               "(b) Gaussian as a segmentation front end:\nrelative component-count error"),
              ("dct.csv", "bd_rate", True, (15, -1), "(c) 8×8 DCT:\nBD-rate vs exact (%)")]
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.7))
    for ax, (f, y, inv, (ylo, yhi), lab) in zip(axes, panels):
        D = pd.read_csv(P / f)
        cost = "LUT_post"
        acc, ni = D.rule0.astype(bool), D.rule1.astype(bool)
        q = -D[y] if inv else D[y]                       # higher is better
        lo, hi = min(ylo, yhi), max(ylo, yhi)
        yy = D[y].replace(np.inf, np.nan).clip(lo, hi).fillna(lo if not inv else hi)
        off = (D[y] < lo) | (D[y] > hi) | ~np.isfinite(D[y])
        # cost/quality front (quality = q, inf BD-rate counts as worst)
        s = D.assign(q=q.replace(-np.inf, -1e18)).sort_values([cost, "q"], ascending=[True, False])
        xs, ys, best = [], [], -np.inf
        for i, r in s.iterrows():
            if r.q > best:
                xs.append(r[cost]); ys.append(yy[i]); best = r.q
        ax.step(xs, ys, where="post", color=INK2, lw=0.8, zorder=1, label="cost/task front")
        for m, col, name in ((acc, BLUE, "PSNR ≥ 30 dB (accepted)"), (~acc, ORANGE, "PSNR < 30 dB (rejected)")):
            for fill, sub in ((True, m & ni), (False, m & ~ni)):
                for edge, mk in ((False, "o"), (True, "v" if not inv else "v")):
                    d = sub & (off == edge) & (D.config != "exact")
                    if not d.any():
                        continue
                    ax.scatter(D[cost][d], yy[d], s=16 if mk == "o" else 20, marker=mk,
                               facecolors=col if fill else "none", edgecolors=col, lw=0.9, zorder=3,
                               label=f"{name}, {'non-inferior' if fill else 'inferior'}" if mk == "o" else None)
        ex = D[D.config == "exact"].iloc[0]
        ax.scatter([ex[cost]], [ex[y]], marker="*", s=90, color=INK, zorder=4, label="exact")
        picks = {"PSNR pick": D[acc].sort_values([cost, "FF_post", "config"]).iloc[0],
                 "task pick": D[ni].sort_values([cost, "FF_post", "config"]).iloc[0]}
        for k, (lab2, r) in enumerate(picks.items()):    # labels at fixed panel positions, leader lines
            ax.annotate(f"{lab2}: {r.config.split('=')[-1]}", (r[cost], yy[r.name]),
                        xytext=(0.97, 0.62 if k else 0.36), textcoords="axes fraction", ha="right", fontsize=6.5,
                        color=INK, arrowprops=dict(arrowstyle="-", color=INK2, lw=0.6, shrinkB=4))
        ax.set_ylim(ylo, yhi)
        ax.set_xlabel(f"Post-route LUTs ({view} view)\n▼ off scale (worse): {int(off.sum())} designs", fontsize=7.5)
        ax.set_ylabel(lab, fontsize=7.5)
        print(f"fig5 {view} {f}: {len(D)} designs, {int(off.sum())} off scale; PSNR pick {picks['PSNR pick'].config} "
              f"({int(picks['PSNR pick'][cost])} LUT, {y} {picks['PSNR pick'][y]:.4g}); task pick "
              f"{picks['task pick'].config} ({int(picks['task pick'][cost])} LUT, {y} {picks['task pick'][y]:.4g}); "
              f"DSP range {int(D.DSP_post.min())}-{int(D.DSP_post.max())}")
    hl = {}
    for ax in axes:                                      # union of the legend entries of all panels
        for h, l in zip(*ax.get_legend_handles_labels()):
            hl.setdefault(l, h)
    fig.legend(list(hl.values()), list(hl.keys()), loc="upper center", ncol=3, fontsize=7, bbox_to_anchor=(0.5, 1.12))
    fig.tight_layout()
    save(fig, out, f"fig5_controls_pareto_{view}")


def main(work, out):
    W, out = Path(work), Path(out)
    out.mkdir(parents=True, exist_ok=True)
    fig1(W, out); fig2(W, out); fig3(W, out); fig4(W, out)
    for view in ("default", "fabric"):
        if (W / "results/pareto_controls" / view / "dct.csv").exists():
            fig5(W, out, view)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
