"""Checks for harris_ref.py and harris_eval.py against independent computations."""
import sys

import cv2
import numpy as np
import skimage.data as skd
from scipy.ndimage import correlate

import harris_ref as HR
import harris_eval as HE

FAIL = 0


def check(name, cond, info=""):
    global FAIL
    print(("PASS " if cond else "FAIL ") + name + (f"  [{info}]" if info else ""))
    FAIL += 0 if cond else 1


def r_independent(img, kn, K, shift=0):
    """R from OpenCV Sobel + scipy correlate, exact integers, valid region 2..H-3."""
    f = img.astype(np.float64)
    gx = cv2.Sobel(f, cv2.CV_64F, 1, 0, ksize=3, borderType=cv2.BORDER_REPLICATE).astype(np.int64)
    gy = cv2.Sobel(f, cv2.CV_64F, 0, 1, ksize=3, borderType=cv2.BORDER_REPLICATE).astype(np.int64)
    gx, gy = gx >> shift, gy >> shift
    w = np.outer([1, 2, 1], [1, 2, 1]).astype(np.int64)
    sxx = correlate(gx * gx, w, mode="constant")
    syy = correlate(gy * gy, w, mode="constant")
    sxy = correlate(gx * gy, w, mode="constant")
    r = ((sxx * syy - sxy * sxy) << K) - kn * (sxx + syy) ** 2
    H, W = img.shape
    out = np.zeros_like(r)
    out[2:H - 2, 2:W - 2] = r[2:H - 2, 2:W - 2]   # only where all inputs are interior values
    return out


rng = np.random.default_rng(7)
imgs = [skd.camera()[100:260, 50:250], skd.coins()[:120, :140], rng.integers(0, 256, (37, 53)).astype(np.uint8),
        (rng.integers(0, 2, (40, 40)) * 255).astype(np.uint8)]
for n_digits, (kn, K) in HR.K_CSD.items():
    for shift in (0, 3):
        ok = all(np.array_equal(HR.response(im, kn=kn, K=K, shift=shift)[0], r_independent(im, kn, K, shift))
                 for im in imgs)
        check(f"R equals the independent OpenCV/scipy computation (k={kn}/2^{K}, shift {shift}, 4 images)", ok)
check("CSD digit counts of kn are 1, 2, 3",
      [__import__("arith_ref").csd_count(HR.K_CSD[d][0]) for d in (1, 2, 3)] == [1, 2, 3])
check("kn = csd_quantise(0.04 * 2^10, N) for N = 1, 2, 3 (the spec's CSD rule)",
      [__import__("arith_ref").csd_quantise(0.04 * 1024, d) for d in (1, 2, 3)] == [HR.K_CSD[d][0] for d in (1, 2, 3)])
check("k values 1/32, 5/128, 41/1024",
      [HR.K_CSD[d][0] / 2 ** HR.K_CSD[d][1] for d in (1, 2, 3)] == [1 / 32, 5 / 128, 41 / 1024])


def nms_brute(R):
    H, W = R.shape
    out = np.zeros((H, W), bool)
    for i in range(3, H - 3):
        for j in range(3, W - 3):
            v = R[i, j]; ok = v > 0
            for di in (-1, 0, 1):
                for dj in (-1, 0, 1):
                    if di == dj == 0:
                        continue
                    n = R[i + di, j + dj]
                    ok &= (v > n) if (i + di) * W + (j + dj) < i * W + j else (v >= n)
            out[i, j] = ok
    return out


Rt = rng.integers(-3, 4, (30, 34)).astype(np.int64)          # many ties
check("NMS equals brute force on a tie-heavy map", np.array_equal(HR.nms_candidates(Rt), nms_brute(Rt)))
plateau = np.zeros((12, 12), np.int64); plateau[5:7, 5:7] = 9
m = HR.nms_candidates(plateau)
check("a 2x2 plateau keeps exactly its first pixel", m.sum() == 1 and m[5, 5])
c = HR.corners(Rt, 5)
rr, cc = np.nonzero(nms_brute(Rt)); lst = sorted(zip(-Rt[rr, cc], rr * Rt.shape[1] + cc, rr, cc))[:5]
check("top-N order: R descending, ties by raster index", [tuple(x) for x in c] == [(r, q) for _, _, r, q in lst])

sq = np.zeros((64, 64), np.uint8); sq[20:44, 20:44] = 255
pts = HR.harris(sq, n_top=4)
want = np.array([[20, 20], [20, 43], [43, 20], [43, 43]])
d = np.array([np.min(np.hypot(*(want - p).T)) for p in pts])
check("white square: the 4 strongest corners lie within 1.5 px of the square's corners", len(pts) == 4 and d.max() <= 1.5,
      [tuple(p) for p in pts])

p = np.array([[10, 20], [30, 40], [50, 60]])
check("project with identity H keeps (x, y) = (col, row) + offset",
      np.allclose(HE.project(p, np.eye(3), 1), [[21, 11], [41, 31], [61, 51]]))
Ht = np.array([[1, 0, 5], [0, 1, -3], [0, 0, 1]], float)      # x + 5, y - 3
check("project with a translation", np.allclose(HE.project(p, Ht, 0), [[25, 7], [45, 27], [65, 47]]))
check("greedy one-to-one matching: 2 of 3 within eps", HE.greedy_matches(np.array([[0., 0], [0, 1], [5, 5]]),
                                                                          np.array([[0., 0.5], [9, 9]]), 1.5) == 1)
r = HE.repeatability(p, p, np.eye(3), (100, 100), (100, 100))
check("repeatability of identical points under identity H = 1", r["rep"] == 1.0 and r["matches"] == 3)
img = skd.camera()
shifted = np.zeros_like(img); shifted[:, 7:] = img[:, :-7]                 # x + 7
p1, p2 = HR.harris(img, 500), HR.harris(shifted, 500)
r = HE.repeatability(p1, p2, np.array([[1, 0, 7], [0, 1, 0], [0, 0, 1]], float), img.shape, img.shape)
check("repeatability under an integer translation >= 0.95", r["rep"] >= 0.95, r)
f = HE.corner_fidelity(p1, p1)
check("corner fidelity of identical sets = 1", f["recall"] == f["precision"] == f["exact_frac"] == 1.0)
print("\nTOTAL FAILURES:", FAIL)
sys.exit(1 if FAIL else 0)
