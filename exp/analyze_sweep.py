"""Analyse the full Sobel configuration sweep (maps from export_sweep.py, counts from Ada
probe_eval_grid.m with the official matcher).

Usage: python analyze_sweep.py <maps_sweep dir> <counts csv (concatenated)> <out prefix> [n_boot]
                              [counts at T0 for maps whose grid lacks it, or -] [T0, default 300]
T0 is the drop-in threshold (the exact design's ODS threshold: 300 raw, see exp/README.md).
Columns *T0* (fomT0_mean, flipT0_mean, FT0, ...) are evaluated at T0.

Per config (input pre-processing as exported, 50 BSDS val images):
  - field metrics of M against exact M, interior pixels, per image then averaged:
    PSNR (peak 255, as in the proposal; and the min over images), SSIM (peak 255), MSE, bias
  - fidelity to the exact design as a drop-in replacement at the exact design's ODS threshold
    T0 = 300: Pratt FOM (ideal = exact edge map) and the fraction of flipped interior pixels
  - quality against human ground truth: dataset P/R/F per T on the config's own grid; ODS (best T,
    first maximum over increasing T, as the BSDS MATLAB code) and OIS; flag when the best T is
    the first or last distinct value of the grid (the optimum may lie outside it)
  - bootstrap over images (seeded) of ODS(config) - ODS(exact), best T re-chosen in every resample
  - optional: F against human labels at the fixed T0 (drop-in), with a paired bootstrap CI
Configs listed in aliases.csv have bit-identical maps to another config on every image and get
its values (column identical_to).
Outputs <out>_summary.csv (one row per config), <out>_perT.csv (dataset P/R/F per config and T).
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.io import loadmat

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "py"))
import metrics as MT  # noqa: E402

T0 = 300


def f1(p, r):
    return np.where(p + r > 0, 2 * p * r / np.maximum(p + r, 1e-300), 0.0)


def main(mapdir, counts, out, nboot=10000, counts300=None, t0=300):
    global T0
    T0 = t0
    mapdir = Path(mapdir)
    G = pd.read_csv(mapdir / "grids.csv")
    EXV = G.loc[G["config"] == "exact", "var"].iloc[0]     # raw__exact or smooth__exact
    PRE = EXV.split("__")[0] + "__"
    AL = pd.read_csv(mapdir / "aliases.csv")
    var2cfg = dict(zip(G["var"], G["config"]))
    C = pd.read_csv(counts)
    C["image"] = C["image"].astype(str)
    assert not C.duplicated(["image", "map", "T"]).any()
    ids = [l for l in (mapdir / "g0" / "manifest.txt").read_text().split() if l]
    assert set(C["image"]) == set(ids), "counts do not cover the manifest"
    # every (map, distinct grid T, image) present
    for r in G.itertuples():
        Ts = sorted(set(int(getattr(r, f"T{i}")) for i in range(1, 20)))
        got = C[C["map"] == r.var]
        assert len(got) == len(Ts) * len(ids), (r.config, len(got), len(Ts) * len(ids))
        assert sorted(got["T"].unique()) == Ts, r.config

    # field metrics and drop-in fidelity, from the maps
    rows = []
    for gdir in sorted(d for d in mapdir.glob("g[0-9]*") if d.is_dir()):
        for iid in ids:
            S = {k: v.astype(np.int64) for k, v in loadmat(gdir / f"{iid}.mat").items() if k.startswith(PRE)}
            M0 = S[EXV]; inner = (slice(1, -1), slice(1, -1)); E0 = M0 >= T0
            for v, M in S.items():
                if v == EXV and gdir.name != "g0":
                    continue
                err = (M[inner] - M0[inner]).astype(float)
                E = M >= T0
                rows.append(dict(image=iid, var=v, mse=np.mean(err ** 2), bias=err.mean(),
                                 psnr255=MT.psnr(M0[inner], M[inner], 255), ssim255=MT.ssim(M0, M, 255),
                                 fomT0=MT.pratt_fom(E0, E), flipT0=float((E[inner] != E0[inner]).mean())))
    FM = pd.DataFrame(rows)
    assert len(FM) == len(G) * len(ids)
    fm = FM.groupby("var").agg(psnr255_mean=("psnr255", "mean"),  # inf if M equals exact M on any image
                               psnr255_min=("psnr255", "min"), ssim255_mean=("ssim255", "mean"),
                               mse_mean=("mse", "mean"), bias_mean=("bias", "mean"),
                               fomT0_mean=("fomT0", "mean"), flipT0_mean=("flipT0", "mean"))
    fm["psnr255_pooled"] = 10 * np.log10(255.0 ** 2 / fm["mse_mean"])  # from the mean MSE over images

    # BSDS: dataset P/R/F per T, ODS, OIS
    perT, summ = [], []
    for r in G.itertuples():
        g = C[C["map"] == r.var]
        Ts = sorted(g["T"].unique())
        agg = g.groupby("T")[["cntR", "sumR", "cntP", "sumP"]].sum().loc[Ts]
        R = agg.cntR / agg.sumR; P = np.where(agg.sumP > 0, agg.cntP / np.maximum(agg.sumP, 1), 1.0)
        F = f1(P, R.values)
        for T, p, rr, ff in zip(Ts, P, R.values, F):
            perT.append(dict(config=r.config, T=T, P=p, R=rr, F=ff))
        b = int(np.argmax(F))  # first maximum over increasing T
        # OIS: per image best T (first max), counts summed
        best = []
        for iid, h in g.groupby("image"):
            h = h.set_index("T").loc[Ts]
            Fi = f1(np.where(h.sumP > 0, h.cntP / np.maximum(h.sumP, 1), 1.0), (h.cntR / h.sumR).values)
            best.append(h.iloc[int(np.argmax(Fi))])
        B = pd.DataFrame(best)
        Ro = B.cntR.sum() / B.sumR.sum(); Po = B.cntP.sum() / B.sumP.sum()
        summ.append(dict(config=r.config, var=r.var, n_T=len(Ts), T_min=Ts[0], T_max=Ts[-1],
                         ods_F=F[b], ods_T=Ts[b], ods_P=P[b], ods_R=R.values[b],
                         ods_at_grid_edge=(b == 0 or b == len(Ts) - 1), ois_F=float(f1(Po, Ro))))
    S = pd.DataFrame(summ).merge(fm, left_on="var", right_index=True, validate="one_to_one")

    # bootstrap of ODS differences against exact
    rng = np.random.default_rng(12345)
    ii = {d: i for i, d in enumerate(ids)}
    arrs = {}
    for r in G.itertuples():
        g = C[C["map"] == r.var]
        Ts = sorted(g["T"].unique())
        A = np.zeros((4, len(ids), len(Ts)))
        ti = {t: i for i, t in enumerate(Ts)}
        for x in g.itertuples():
            A[:, ii[x.image], ti[x.T]] = (x.cntR, x.sumR, x.cntP, x.sumP)
        arrs[r.var] = A
    samples = [rng.integers(0, len(ids), len(ids)) for _ in range(nboot)]
    W = np.stack([np.bincount(s, minlength=len(ids)) for s in samples])  # resample weights [boot, image]

    def ods_boot(A):
        cR, sR, cP, sP = (np.einsum("bi,it->bt", W, A[k]) for k in range(4))
        R = cR / sR; P = np.where(sP > 0, cP / np.maximum(sP, 1), 1.0)
        return f1(P, R).max(axis=1)

    ex = ods_boot(arrs[EXV])
    lo, hi, pgt = [], [], []
    for v in S["var"]:
        d = ods_boot(arrs[v]) - ex
        lo.append(np.percentile(d, 2.5)); hi.append(np.percentile(d, 97.5)); pgt.append(np.mean(d > 0))
    S["ods_minus_exact"] = S["ods_F"] - float(S.loc[S["var"] == EXV, "ods_F"].iloc[0])
    S["ci95_lo"], S["ci95_hi"], S["p_boot_gt0"] = lo, hi, pgt
    # drop-in at the exact design's ODS threshold: F against human labels at T0
    if counts300:
        C3 = pd.read_csv(counts300); C3["image"] = C3["image"].astype(str)
        both = pd.concat([C[C["T"] == T0], C3], ignore_index=True)
        assert not both.duplicated(["image", "map", "T"]).any() and (both["T"] == T0).all()
        fT0, lT0, hT0 = [], [], []
        A3 = {}
        for v in S["var"]:
            g = both[both["map"] == v].set_index("image").loc[ids]
            assert len(g) == len(ids), v
            A3[v] = g[["cntR", "sumR", "cntP", "sumP"]].to_numpy(float).T      # [4, image]

        def f_boot(A):
            cR, sR, cP, sP = (W @ A[k] for k in range(4))
            return f1(np.where(sP > 0, cP / np.maximum(sP, 1), 1.0), cR / sR)
        e3 = f_boot(A3[EXV])
        for v in S["var"]:
            A = A3[v]
            fT0.append(float(f1(A[2].sum() / A[3].sum() if A[3].sum() else 1.0, A[0].sum() / A[1].sum())))
            d = f_boot(A) - e3
            lT0.append(np.percentile(d, 2.5)); hT0.append(np.percentile(d, 97.5))
        S["FT0"] = fT0
        S["FT0_minus_exact"] = S["FT0"] - float(S.loc[S["var"] == EXV, "FT0"].iloc[0])
        S["FT0_ci95_lo"], S["FT0_ci95_hi"] = lT0, hT0
    S["identical_to"] = ""
    # aliases inherit the values of the config they equal
    extra = []
    for a in AL.itertuples():
        row = S[S["config"] == a.identical_to].iloc[0].copy()
        row["config"], row["identical_to"] = a.config, a.identical_to
        extra.append(row)
    S = pd.concat([S, pd.DataFrame(extra)], ignore_index=True)
    # per-image table (added 2026-11-06, extra output only): field metrics, drop-in fidelity, and the
    # image's own P/R/F at its config's dataset ODS threshold (counts of that image only)
    odsT = dict(zip(S["var"], S["ods_T"]))
    PI = FM.assign(config=FM["var"].map(var2cfg))
    fr = []
    for x in PI.itertuples():
        h = C[(C["map"] == x.var) & (C["image"] == x.image) & (C["T"] == odsT[x.var])].iloc[0]
        p = h.cntP / h.sumP if h.sumP > 0 else 1.0
        fr.append(dict(T_ods=int(odsT[x.var]), P_at_ods=p, R_at_ods=h.cntR / h.sumR, F_at_ods=float(f1(p, h.cntR / h.sumR))))
    PI = pd.concat([PI.reset_index(drop=True), pd.DataFrame(fr)], axis=1)
    PI.to_csv(f"{out}_per_image.csv", index=False)
    S.to_csv(f"{out}_summary.csv", index=False)
    pd.DataFrame(perT).to_csv(f"{out}_perT.csv", index=False)
    pd.set_option("display.width", 250); pd.set_option("display.max_rows", 500)
    cols = ["config", "psnr255_pooled", "fomT0_mean", "ods_F", "ods_T", "ods_at_grid_edge", "ois_F",
            "ods_minus_exact", "ci95_lo", "ci95_hi"] + (["FT0", "FT0_minus_exact"] if counts300 else [])
    print(f"{len(ids)} images, {len(G)} distinct maps + {len(AL)} aliases, {nboot} bootstrap resamples")
    print(S[cols].sort_values("psnr255_pooled", ascending=False).round(4).to_string(index=False))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4]) if len(sys.argv) > 4 else 10000,
         sys.argv[5] if len(sys.argv) > 5 and sys.argv[5] != "-" else None,
         int(sys.argv[6]) if len(sys.argv) > 6 else 300)
