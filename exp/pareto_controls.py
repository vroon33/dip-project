"""Cost against quality for the Gaussian and DCT controls and the segmentation pipeline
(proposal objective 2). PROPOSAL (datapaths, metrics). Costs: post-route LUTs at 10 ns from
hw/{gauss,dct,otsu,open}_hls/postroute.csv (hw/collect_postroute.py); DSP and BRAM are listed.

Usage: python pareto_controls.py <work dir> [default|fabric]
  default: HLS's own binding (multipliers may use DSP48s; LUT counts then mix with DSP counts)
  fabric : builds_fabric (syn.op=op:mul impl:fabric), 0 DSP expected, so LUTs are the whole cost
           (hw/*/postroute_fabric.csv)
Rules, margins as fixed before the data (exp/controls_sweep.py, exp/seg_sweep.py):
  Gaussian as a smoother  : PSNR >= 30 dB  vs  denoising CI lower > -0.1 dB
  Gaussian as a front end : PSNR >= 30 dB  vs  component-error CI upper < 0.01
  DCT                     : PSNR >= 30 dB  vs  BD-rate CI upper < 1%
  Segmentation pipeline   : cost = Gaussian + Otsu + opening; front-end PSNR >= 30 dB and output
                            PSNR >= 30 dB  vs  component-error CI upper < 0.01
Each rule picks its cheapest accepted design (ties -> fewer FF, then name). A design is on the
front if no design has <= cost and better quality, or < cost and equal quality (quality = the task
metric's point estimate, higher is better).
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd


def front(df, q, cost):
    return np.array([not (((df[cost] <= c) & (df[q] > v)) | ((df[cost] < c) & (df[q] >= v))).any()
                     for c, v in zip(df[cost], df[q])])


def report(name, D, cost, quality, rules):
    D = D.copy()
    D["on_front"] = front(D, quality, cost)
    ex = D[D.config.str.replace("g:", "") == "exact"].iloc[0]
    print(f"\n=== {name}: {len(D)} designs; exact {int(ex[cost])} {cost}, {quality} {ex[quality]:.4g}; "
          f"front: {int(D.on_front.sum())} designs")
    for i, (lab, mask) in enumerate(rules):
        D[f"rule{i}"] = mask.values
        d = D[mask].sort_values([cost, "FF_post", "config"])
        if d.empty:
            print(f"  {lab:40s}: none accepted")
            continue
        p = d.iloc[0]
        print(f"  {lab:40s}: {int(mask.sum()):3d} accepted; pick {p.config} ({int(p[cost])} {cost} = "
              f"{100 * (p[cost] / ex[cost] - 1):+.1f}% vs exact, {int(p.DSP_post)} DSP, {int(p.BRAM_post)} BRAM; "
              f"{quality} {p[quality]:.4g}); on front: {p.on_front}")
    if OUT is not None:
        f = OUT / f"{name.split(' (')[0].lower().replace(' ', '_')}.csv"
        D.to_csv(f, index=False)
        print(f"  table -> {f} (rule<i> = acceptance by the i-th rule above)")
    return D


OUT = None


def main(work, view="default"):
    W = Path(work)
    csv = {"default": "postroute.csv", "fabric": "postroute_fabric.csv"}[view]
    print(f"cost view: {view} (hw/*_hls/{csv})")
    global OUT
    OUT = W / "results" / "pareto_controls" / view
    OUT.mkdir(parents=True, exist_ok=True)
    # Otsu has no fabric view: with every multiplier in logic its 124-bit compare products do not close
    # 10 ns (best 10.10 ns at 10,746 LUT with mul latency 4, the maximum HLS accepts, plus Vivado
    # retiming and a performance strategy; hw/otsu_hls/README.md). So the fabric view covers the
    # Gaussian (both uses) and the DCT, and the pipeline is reported in the default view only.
    kernels = ("gauss", "dct", "otsu", "open") if view == "default" else ("gauss", "dct")
    hw = {k: pd.read_csv(W / f"hw/{k}_hls/{csv}") for k in kernels}
    for k, h in hw.items():
        bad = h[(h.csim_pass != h.csim_sets) | (h.cosim != "Pass") | ~h.timing_met]
        assert bad.empty, (k, list(bad.config))
        print(f"  {k}: {len(h)} builds, all csim/cosim/timing OK; DSP range {h.DSP_post.min()}-{h.DSP_post.max()}")
    cols = ["config", "LUT_post", "FF_post", "DSP_post", "BRAM_post"]
    G = pd.read_csv(W / "results/controls/gauss_summary.csv").merge(hw["gauss"][cols], on="config", validate="one_to_one")
    assert len(G) == 85, len(G)
    G["psnr"] = G.psnr_field.replace(np.inf, 1e3)
    report("Gaussian as a smoother (denoising change, dB)", G, "LUT_post", "dpsnr_dn",
           [("PSNR >= 30 dB", G.psnr >= 30), ("task: non-inferior, 0.1 dB", G.dpsnr_dn_lo > -0.1),
            ("task: non-inferior, 0.25 dB", G.dpsnr_dn_lo > -0.25)])
    S = pd.read_csv(W / "results/seg/seg_summary.csv")
    Sg = S[S.config.str.startswith("g:")].assign(config=lambda d: d.config.str[2:])
    GF = Sg.merge(hw["gauss"][cols], on="config", validate="one_to_one")
    GF["neg_comp_err"] = -GF.comp_err
    report("Gaussian as a segmentation front end (- component error)", GF, "LUT_post", "neg_comp_err",
           [("front-end PSNR >= 30 dB", GF.psnr_gauss >= 30), ("task: non-inferior, 0.01", GF.comp_err_hi < 0.01),
            ("task: non-inferior, 0.02", GF.comp_err_hi < 0.02)])
    T = pd.read_csv(W / "results/controls/dct_summary.csv")
    T = T[T.config != "float"].merge(hw["dct"][cols], on="config", validate="one_to_one")
    assert len(T) == 30, len(T)
    T["neg_bd_rate"] = -T.bd_rate.replace(np.inf, 1e9)
    T["psnr"] = T.psnr_field.replace(np.inf, 1e3)
    report("DCT (- BD-rate %)", T, "LUT_post", "neg_bd_rate",
           [("PSNR >= 30 dB", T.psnr >= 30), ("task: BD-rate CI upper < 1%", T.bd_rate_hi < 1.0),
            ("task: BD-rate CI upper < 2%", T.bd_rate_hi < 2.0)])
    if view != "default":
        print("\npipeline: default view only (Otsu does not close 10 ns with all multipliers in logic)")
        return
    # full pipeline cost: Gaussian + Otsu + opening (one approximation at a time)
    gx = hw["gauss"].set_index("config").loc["exact"]
    ox = hw["otsu"].set_index("config").loc["exact"]
    op = hw["open"].set_index("config").loc["exact"]
    rows = []
    for r in S.itertuples():
        if r.config.startswith("g:"):
            g, o = hw["gauss"].set_index("config").loc[r.config[2:]], ox
        else:
            o = hw["otsu"].set_index("config").loc[{"otsu_b": "b", "otsu_k": "k"}[r.config[:6]] + r.config[6:]]
            g = gx
        rows.append(dict(config=r.config, **{c: int(g[c] + o[c] + op[c]) for c in cols[1:]}))
    P = S.merge(pd.DataFrame(rows), on="config", validate="one_to_one")
    P["neg_comp_err"] = -P.comp_err
    print(f"\npipeline cost of the exact design: Gaussian {int(gx.LUT_post)} + Otsu {int(ox.LUT_post)} + "
          f"opening {int(op.LUT_post)} LUT")
    report("Segmentation pipeline (- component error), cost = Gaussian + Otsu + opening", P, "LUT_post", "neg_comp_err",
           [("front-end PSNR >= 30 dB (Otsu configs: inf)", P.psnr_gauss >= 30),
            ("output PSNR >= 30 dB", P.psnr_out >= 30),
            ("task: non-inferior, 0.01", P.comp_err_hi < 0.01), ("task: non-inferior, 0.02", P.comp_err_hi < 0.02)])


if __name__ == "__main__":
    main(*sys.argv[1:3])
