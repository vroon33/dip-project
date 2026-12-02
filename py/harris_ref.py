"""Integer Harris corner detector, bit-accurate reference. PROPOSAL: not agreed with the team.

Datapath (all integer, no division):
  1. Ix, Iy = Sobel Gx, Gy from arith_ref.sobel (same adder slots u8/u12g/s12 and the same
     G-point truncate/round options). |Ix|, |Iy| <= 1020 (10 bits).
  2. Optional gradient shift s >= 0: Ix >> s, Iy >> s (floor, arithmetic). This narrows the
     multipliers, as Jasani et al. (TCSVT 2018) truncate m bits at the gradient stage. The scale is
     NOT restored (R shrinks by 2^(4s)); corners are chosen by rank (top N), which is scale-free.
  3. Products through one multiplier slot 'm11' (11x11 unsigned; exact '*' or an EvoApproxLib
     mul11u circuit): A = |Ix|*|Ix|, B = |Iy|*|Iy|, P = |Ix|*|Iy|, C = sign(Ix)*sign(Iy)*P.
  4. Window: 3x3 binomial [1 2 1]^T [1 2 1] (weights sum to 16), exact integer sums:
     Sxx = sum w*A, Syy = sum w*B, Sxy = sum w*C.  Sxx, Syy < 16 * 1020^2 < 2^24.
  5. Response with k = kn / 2^K:  R = 2^K * (Sxx*Syy - Sxy^2) - kn * (Sxx + Syy)^2.
     R = 2^K * (det - k * trace^2) exactly. With K <= 10 and kn <= 64 it fits int64 (asserted).
     CSD axis: k = 0.04 quantised to 1, 2, 3 nonzero CSD digits = 1/32, 5/128, 41/1024 (K = 10).
  6. Corners: R > 0 and a 3x3 local maximum. Ties: a pixel must be strictly greater than the
     neighbours before it in raster order and >= the neighbours after it (keeps the first of a
     plateau). Then the top N by R (ties: raster order).
Valid region: Sobel output rows/cols 1..H-2, window 2..H-3, NMS 3..H-4. R outside 2..H-3 is 0.
"""
import numpy as np

import arith_ref as A

K_CSD = {1: (32, 10), 2: (40, 10), 3: (41, 10)}   # kn, K: 1/32, 5/128, 41/1024
W3 = np.array([[1, 2, 1], [2, 4, 2], [1, 2, 1]], np.int64)


def mul_m11(a, b, mult=None):
    """11x11 unsigned multiplier slot. a, b: int64 arrays in [0, 2047]."""
    assert a.min() >= 0 and b.min() >= 0 and a.max() < 2048 and b.max() < 2048
    if mult is None:
        return a * b
    import eal
    return eal.call(mult, a, b)


def window3(x):
    """3x3 binomial-weighted sum over the valid region of x (shape H-2 x W-2 for H x W input)."""
    H, W = x.shape
    s = np.zeros((H - 2, W - 2), np.int64)
    for i in range(3):
        for j in range(3):
            s += W3[i, j] * x[i:H - 2 + i, j:W - 2 + j]
    return s


def response(img, kn=41, K=10, shift=0, point="none", mode="trn", qk=0, adders=None, mult=None):
    """Harris response R (int64, HxW, 0 outside rows/cols 2..H-3) and the intermediate values."""
    sb = A.sobel(img, 0, point=point, mode=mode, k=qk, adders=adders)
    gx = sb["gx"][1:-1, 1:-1] >> shift
    gy = sb["gy"][1:-1, 1:-1] >> shift
    ax, ay = np.abs(gx), np.abs(gy)
    a = mul_m11(ax, ax, mult)
    b = mul_m11(ay, ay, mult)
    p = mul_m11(ax, ay, mult)
    c = np.sign(gx) * np.sign(gy) * p
    sxx, syy, sxy = window3(a), window3(b), window3(c)
    assert max(sxx.max(), syy.max(), np.abs(sxy).max()) < (1 << 26)   # also covers approximate products
    det = sxx * syy - sxy * sxy
    tr = sxx + syy
    assert 0 <= K <= 10 and 0 <= kn <= 64   # with Sxx, Syy < 2^26: det << K < 2^62, kn * tr^2 < 2^60
    r = (det << K) - kn * tr * tr
    H, W = img.shape
    R = np.zeros((H, W), np.int64)
    R[2:H - 2, 2:W - 2] = r
    return R, dict(gx=gx, gy=gy, sxx=sxx, syy=syy, sxy=sxy, wraps=sb["wraps"])


def nms_candidates(R):
    """Boolean HxW map of local maxima (rules in the module docstring), rows/cols 3..H-4, R > 0."""
    H, W = R.shape
    c = R[3:H - 3, 3:W - 3]
    keep = c > 0
    for di in (-1, 0, 1):
        for dj in (-1, 0, 1):
            if di == 0 and dj == 0:
                continue
            n = R[3 + di:H - 3 + di, 3 + dj:W - 3 + dj]
            before = di < 0 or (di == 0 and dj < 0)
            keep &= (c > n) if before else (c >= n)
    out = np.zeros((H, W), bool)
    out[3:H - 3, 3:W - 3] = keep
    return out


def corners(R, n_top):
    """Top-n_top local maxima as an int array of (row, col), sorted by R descending, ties by
    raster index ascending."""
    m = nms_candidates(R)
    rr, cc = np.nonzero(m)                     # raster order
    v = R[rr, cc]
    order = np.lexsort((rr * R.shape[1] + cc, -v))   # primary: -R, secondary: raster index
    order = order[:n_top]
    return np.stack([rr[order], cc[order]], axis=1)


def harris(img, n_top=1000, **kw):
    R, _ = response(img, **kw)
    return corners(R, n_top)
