"""Checks for seg_ref.py (Otsu and binary opening) against independent implementations."""
import sys

import numpy as np
import skimage.data as skd
from scipy.ndimage import binary_opening
from skimage.filters import threshold_otsu

import seg_ref as S

FAIL = 0


def check(name, cond, info=""):
    global FAIL
    print(("PASS " if cond else "FAIL ") + name + (f"  [{info}]" if info != "" else ""))
    FAIL += 0 if cond else 1


def otsu_float(values, bits=8):
    """Brute force: between-class variance in float64 from its definition, first maximum."""
    v = values.astype(np.int64).ravel() >> (8 - bits)
    L = 1 << bits
    best, bs = -1, -1.0
    for t in range(L - 1):
        c0, c1 = v[v <= t], v[v > t]
        if len(c0) == 0 or len(c1) == 0:
            continue
        w0, w1 = len(c0) / len(v), len(c1) / len(v)
        s = w0 * w1 * (c0.mean() - c1.mean()) ** 2
        if s > bs * (1 + 1e-12):
            best, bs = t, s
    return -1 if best < 0 else (best + 1) * (1 << (8 - bits)) - 1


rng = np.random.default_rng(5)
bimodal = np.clip(np.concatenate([rng.normal(60, 12, 3000), rng.normal(170, 20, 5000)]), 0, 255).astype(np.uint8)
imgs = {"camera": skd.camera(), "coins": skd.coins(), "moon": skd.moon(), "page": skd.page(),
        "random": rng.integers(0, 256, (61, 47)).astype(np.uint8), "bimodal": bimodal.reshape(80, 100)}
for name, im in imgs.items():
    t = S.otsu_threshold(im)
    check(f"Otsu {name}: integer threshold equals float brute force", t == otsu_float(im), t)
    sk = threshold_otsu(im)
    check(f"Otsu {name}: equals skimage threshold_otsu (foreground p > t)", np.array_equal(im > t, im > sk),
          f"ours {t}, skimage {sk}")
for bits in (7, 6, 5, 4):
    ok = all(S.otsu_threshold(im, bits) == otsu_float(im, bits) for im in imgs.values())
    check(f"Otsu with {bits}-bit histogram equals float brute force on the reduced values", ok)
check("two-valued image: threshold separates the two values", S.otsu_threshold(np.array([10, 10, 200, 200])) in range(10, 200))
check("constant image: no threshold (-1)", S.otsu_threshold(np.full(50, 77)) == -1)
same = [S.otsu_threshold(im, 8, 2) == S.otsu_threshold(im) for im in imgs.values()]
check("word length k = 2 keeps the exact threshold on these 6 images", all(same), same)

for name in ("camera", "coins", "random"):
    b = imgs[name] > S.otsu_threshold(imgs[name])
    check(f"opening equals scipy binary_opening (3x3, border_value 0) on {name}",
          np.array_equal(S.opening(b), binary_opening(b, structure=np.ones((3, 3), bool), border_value=0)))
g = np.zeros((9, 9), np.uint8)
g[2:7, 2:7] = 200
bb = S.binarise(g, 100)
check("binarise sets the 2-pixel border to 0", not bb[:2].any() and not bb[-2:].any() and not bb[:, :2].any()
      and not bb[:, -2:].any() and bb[2:7, 2:7].all())
x = np.zeros((7, 7), bool)
x[3, 3] = True
check("opening removes an isolated pixel", not S.opening(x).any())
y = np.zeros((9, 9), bool)
y[2:7, 2:7] = True
check("opening keeps a 5x5 square", np.array_equal(S.opening(y), y))
print("\nTOTAL FAILURES:", FAIL)
sys.exit(1 if FAIL else 0)
