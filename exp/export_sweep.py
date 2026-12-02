"""Export gradient-magnitude maps of the full Sobel configuration sweep for the official BSDS
evaluation on Ada, with a per-config threshold grid.

Usage: python export_sweep.py <BSDS500 data dir> <split> <n_images> <out dir> <n_groups> [pre] [T_lo T_hi]
  pre = raw (default) or smooth (3x3 binomial, export_maps.smooth, PROPOSAL); the exact grid is
  T_lo..T_hi in steps of 10 (default 240..420, which contains the raw exact ODS threshold).

Configs (input as given by pre): exact; {M,G}-{trn,rnd}-k, k = 1..6; every EvoApproxLib adder in
one slot (u8: all four first-stage sums; u12: u12g and u12m together; s12: both differences);
plus the two multi-slot configs that were implemented earlier. Names as in hw/sobel_hls/builds.

Maps that are identical to an earlier map on every image are not exported again; they are listed
as aliases in <out>/aliases.csv (their BSDS results equal those of the map they alias).

Threshold grid per map: the exact design uses T_exact = 240, 250, ..., 420 (19 values, the range
that contains its ODS threshold). For every other map, grid point i is the smallest integer T at
which the pooled edge density (interior pixels with M >= T, over all images) is not above the
exact design's density at T_exact[i]. So every map is evaluated at the same 19 operating points
of edge density; a best T at the end of a map's grid is flagged by the analysis.

Writes <out>/g<j>/<iid>.mat (int16 variables raw__<sanitised name>), <out>/g<j>/manifest.txt,
<out>/grids.csv (name,var,T1..T19), <out>/aliases.csv, <out>/density.npz (pooled histograms).
"""
import csv
import sys
from pathlib import Path

import numpy as np
from scipy.io import savemat
from skimage.io import imread

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "py"))
import arith_ref as A  # noqa: E402

T_EXACT = list(range(240, 421, 10))   # replaced in main() when T_lo, T_hi are given
PRE = "raw"
NBIN = 8192  # M of a 13-bit adder output is < 8192


def configs():
    lib = list(csv.DictReader(open(HERE.parent / "hw/evoapprox_characterize/lib_params.csv")))
    out = ["exact"] + [f"{p}-{m}-{k}" for p in "MG" for m in ("trn", "rnd") for k in range(1, 7)]
    for r in lib:
        c = r["circuit"]
        out.append({"u8": f"exact+u8={c}", "u12": f"exact+u12g={c}+u12m={c}", "s12": f"exact+s12={c}"}[r["slot"]])
    out += ["G-rnd-3+s12=add12se_5CX",
            EXTREME]
    return out


def parse(cfg):
    base, *ads = cfg.split("+")
    adders = dict(a.split("=") for a in ads)
    if base == "exact":
        return dict(point="none", mode="trn", k=0, adders=adders)
    p, m, k = base.split("-")
    return dict(point=p, mode=m, k=int(k), adders=adders)


EXTREME = "M-trn-2+u8=add8u_88L+u12g=add12u_2MB+u12m=add12u_1KC+s12=add12se_529"


def var(cfg):
    if cfg == EXTREME:  # sanitised name is longer than MATLAB's 63-character limit
        return PRE + "__extreme"
    v = PRE + "__" + cfg.replace("+", "_").replace("=", "_").replace("-", "_")
    assert v.replace("_", "a").isalnum() and len(v) <= 63, v  # valid MATLAB name
    return v


def main(data, split, n, outdir, ngroups, pre="raw", tlo=240, thi=420):
    global T_EXACT, PRE
    assert pre in ("raw", "smooth")
    PRE, T_EXACT = pre, list(range(tlo, thi + 1, 10))
    from export_maps import smooth
    data, outdir = Path(data), Path(outdir); outdir.mkdir(parents=True, exist_ok=True)
    ids = sorted(p.stem for p in (data / "images" / split).glob("*.jpg"))[:n]
    cfgs = configs()
    assert len(set(map(var, cfgs))) == len(cfgs)
    hist = {c: np.zeros(NBIN, np.int64) for c in cfgs}
    same_as = {c: None for c in cfgs}       # candidate alias, checked on every image
    maps = {}
    for iid in ids:
        gray = A.to_gray(imread(data / "images" / split / f"{iid}.jpg"))
        if PRE == "smooth":
            gray = smooth(gray)
        cur = {}
        for c in cfgs:
            P = parse(c)
            o = A.sobel(gray, 0, point=P["point"], mode=P["mode"], k=P["k"], adders=P["adders"] or None)
            assert o["wraps"] == 0, (c, iid)
            M = o["mag"].astype(np.int64)
            assert M.min() >= 0 and M.max() < NBIN and (M[0] == 0).all() and (M[:, 0] == 0).all()
            hist[c] += np.bincount(M[1:-1, 1:-1].ravel(), minlength=NBIN)
            cur[c] = M.astype(np.int16)  # < 8192, fits; keeps 50 images x 105 maps in ~1.6 GB
        for i, c in enumerate(cfgs):        # aliases: first earlier config with an identical map
            if iid == ids[0]:
                same_as[c] = [d for d in cfgs[:i] if np.array_equal(cur[c], cur[d])]
            else:
                same_as[c] = [d for d in same_as[c] if np.array_equal(cur[c], cur[d])]
        maps[iid] = cur
    alias = {c: (same_as[c][0] if same_as[c] else None) for c in cfgs}
    uniq = [c for c in cfgs if alias[c] is None]
    # density-matched grids
    surv = {c: np.cumsum(hist[c][::-1])[::-1] for c in cfgs}   # surv[c][T] = #pixels with M >= T
    grids = {}
    for c in uniq:
        if c == "exact":   # (M is even, so T - 1 would give the same map; keep the round values)
            grids[c] = T_EXACT
            continue
        g = []
        for Te in T_EXACT:
            target = surv["exact"][Te]
            T = int(np.argmax(surv[c] <= target))                 # smallest T with count <= target
            g.append(T)
        grids[c] = g
    assert all(surv["exact"][T - 1] == surv["exact"][T] for T in T_EXACT)  # odd T-1 is equivalent
    # groups of maps (exact goes in every group: probe_eval needs it as the tolerance reference)
    others = [c for c in uniq if c != "exact"]
    groups = [others[j::ngroups] for j in range(ngroups)]
    for j, gr in enumerate(groups):
        gd = outdir / f"g{j}"; gd.mkdir(exist_ok=True)
        for iid in ids:
            savemat(gd / f"{iid}.mat", {var(c): maps[iid][c].astype(np.int16) for c in ["exact"] + gr},
                    do_compression=True)
        (gd / "manifest.txt").write_text("\n".join(ids) + "\n")
    with open(outdir / "grids.csv", "w", newline="") as fp:
        w = csv.writer(fp)
        w.writerow(["config", "var", "group"] + [f"T{i + 1}" for i in range(len(T_EXACT))])
        for c in uniq:
            grp = -1 if c == "exact" else next(j for j, gr in enumerate(groups) if c in gr)
            w.writerow([c, var(c), grp] + grids[c])
    with open(outdir / "aliases.csv", "w", newline="") as fp:
        w = csv.writer(fp); w.writerow(["config", "identical_to"])
        for c in cfgs:
            if alias[c]:
                w.writerow([c, alias[c]])
    np.savez_compressed(outdir / "density.npz", configs=np.array(cfgs), hist=np.stack([hist[c] for c in cfgs]))
    print(f"{len(ids)} images, {len(cfgs)} configs, {len(uniq)} distinct maps, {len(groups)} groups -> {outdir}")
    for c in cfgs:
        if alias[c]:
            print(f"  alias: {c} == {alias[c]}")


if __name__ == "__main__":
    extra = sys.argv[6:]
    main(sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4], int(sys.argv[5]),
         extra[0] if extra else "raw", *(int(x) for x in extra[1:3]))
