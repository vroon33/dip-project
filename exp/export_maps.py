"""Export gradient-magnitude maps for the BSDS evaluation on Ada (official MATLAB benchmark).

Usage: python export_maps.py <BSDS500 data dir> <split> <n_images> <out dir> <set>
  set = phase0 : exact, A_dither2, B_offset2   for pre in {raw, smooth}
  set = hw     : exact + the hardware configs of probe_phase0.HW, pre = raw
Writes <out>/<iid>.mat with int16 arrays named <pre>__<config> (border = 0, as in the spec) and
<out>/manifest.txt (one image id per line).
Smoothing (PROPOSAL, proposal section 3.1 says "Gaussian-smoothed", kernel not specified):
3x3 binomial [1 2 1]^T[1 2 1]/16, integer, round half up, edge-replicated border.
"""
import sys
from pathlib import Path
import numpy as np
from scipy.io import savemat
from skimage.io import imread
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "py"))
import arith_ref as A  # noqa: E402

HW = [  # same list as probe_phase0.py
    ("M-trn-1", "M", "trn", 1, None), ("M-rnd-1", "M", "rnd", 1, None),
    ("M-trn-2", "M", "trn", 2, None), ("M-rnd-2", "M", "rnd", 2, None),
    ("M-trn-3", "M", "trn", 3, None), ("M-rnd-3", "M", "rnd", 3, None),
    ("G-trn-2", "G", "trn", 2, None), ("G-rnd-2", "G", "rnd", 2, None),
    ("u8=add8u_8BB", "none", "trn", 0, {"u8": "add8u_8BB"}),
    ("u8=add8u_8LL", "none", "trn", 0, {"u8": "add8u_8LL"}),
    ("u12=add12u_0FY", "none", "trn", 0, {"u12g": "add12u_0FY", "u12m": "add12u_0FY"}),
    ("u12=add12u_013", "none", "trn", 0, {"u12g": "add12u_013", "u12m": "add12u_013"}),
]


def smooth(g):
    p = np.pad(g.astype(np.int64), 1, mode="edge"); k = np.array([1, 2, 1])
    s = sum(k[i] * k[j] * p[i:i + g.shape[0], j:j + g.shape[1]] for i in range(3) for j in range(3))
    return ((s + 8) >> 4).astype(np.uint8)


def maps_for(gray, iid, which):
    out = {}
    pres = ("raw", "smooth") if which == "phase0" else ("raw",)
    for pre in pres:
        img = gray if pre == "raw" else smooth(gray)
        M0 = A.sobel(img, 0)["mag"].astype(np.int64)
        out[f"{pre}__exact"] = M0
        if which == "phase0":
            rng = np.random.default_rng(int(iid))
            MA = M0.copy(); MA[1:-1, 1:-1] += rng.choice(np.array([-2, 2]), size=MA[1:-1, 1:-1].shape)
            MB = M0.copy(); MB[1:-1, 1:-1] -= 2
            out[f"{pre}__A_dither2"] = MA; out[f"{pre}__B_offset2"] = MB
        else:
            for name, point, mode, k, ad in HW:
                o = A.sobel(img, 0, point=point, mode=mode, k=k, adders=ad)
                assert o["wraps"] == 0
                out[f"{pre}__{name.replace('=', '_').replace('-', '_')}"] = o["mag"].astype(np.int64)
    for k, v in out.items():
        assert k.replace("_", "a").isalnum(), k  # valid MATLAB name
        assert v.min() >= -2 and v.max() <= 1532, (k, v.min(), v.max())
        out[k] = v.astype(np.int16)
    return out


def main(data, split, n, outdir, which):
    data, outdir = Path(data), Path(outdir); outdir.mkdir(parents=True, exist_ok=True)
    ids = sorted(p.stem for p in (data / "images" / split).glob("*.jpg"))[:n]
    for iid in ids:
        gray = A.to_gray(imread(data / "images" / split / f"{iid}.jpg"))
        savemat(outdir / f"{iid}.mat", maps_for(gray, iid, which), do_compression=True)
    (outdir / "manifest.txt").write_text("\n".join(ids) + "\n")
    print(f"{len(ids)} images -> {outdir}")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4], sys.argv[5])
