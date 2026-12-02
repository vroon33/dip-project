"""Segmentation pipeline for the decision-valued operators Otsu and binary morphology.
PROPOSAL: datapath, approximation axes and metrics are not agreed with the team.

Pipeline: gray image -> Gaussian (py/controls_ref.gaussian, any of its approximate configs) ->
Otsu threshold over the valid region (rows/cols 2..H-3) -> binary map (p > t) -> binary opening
with a 3x3 square -> metrics against the exact pipeline's output.

Otsu, integer datapath (exact for bits = 8, k = 0):
  histogram of the top `bits` bits of the pixel (2^bits bins), N pixels;
  w(t) = sum_{i<=t} h(i), m(t) = sum_{i<=t} i h(i), mT = m(L-1);
  n(t) = N m(t) - mT w(t)   (|n| < 2^44 for N <= 2^18),  d(t) = w(t) (N - w(t))   (< 2^36);
  between-class variance sigma_B^2(t) = n(t)^2 / (N^2 d(t)); the threshold maximises n^2 / d,
  compared without division: t beats the best b if n_t^2 d_b > n_b^2 d_t (exact rational compare);
  first maximum wins (smallest t); thresholds with d(t) = 0 (an empty class) are skipped.
  Approximation axes:
    bits b < 8 : histogram of p >> (8 - b); the threshold t_b maps back to t = (t_b + 1) 2^(8-b) - 1
    word length k: |n| >> k and d >> 2k replace n and d in the compare (the scale of n^2/d is kept);
             thresholds whose truncated d is 0 are skipped. Products shrink from 124 to 124 - 4k bits.
Opening: erosion then dilation with a 3x3 square, pixels outside the image count as 0 (equal to
scipy.ndimage.binary_opening with border_value = 0). The 2-pixel Gaussian border is set to 0 first.
"""
from __future__ import annotations

import numpy as np

VALID = (slice(2, -2), slice(2, -2))


def otsu_threshold(values: np.ndarray, bits: int = 8, k: int = 0) -> int:
    """Otsu threshold on 8-bit values (1-D or any shape). Returns t in 8-bit units (foreground p > t),
    or -1 if no threshold has two nonempty classes."""
    assert 1 <= bits <= 8 and k >= 0
    v = values.astype(np.int64).ravel() >> (8 - bits)
    L = 1 << bits
    h = np.bincount(v, minlength=L)
    N = int(h.sum())
    w = np.cumsum(h)
    m = np.cumsum(np.arange(L) * h)
    mT = int(m[-1])
    best, bn2, bd = -1, 0, 1
    for t in range(L - 1):
        wt, mt = int(w[t]), int(m[t])
        d = wt * (N - wt)
        if d == 0:
            continue
        n = abs(N * mt - mT * wt) >> k
        d >>= 2 * k
        if d == 0:
            continue
        n2 = n * n
        if best < 0 or n2 * bd > bn2 * d:          # Python ints: exact, no overflow
            best, bn2, bd = t, n2, d
    if best < 0:
        return -1
    return (best + 1) * (1 << (8 - bits)) - 1


def binarise(img: np.ndarray, t: int) -> np.ndarray:
    """p > t on the valid region, 0 on the 2-pixel border."""
    out = np.zeros(img.shape, bool)
    out[VALID] = img[VALID] > t
    return out


def _shifts(b):
    p = np.pad(b, 1, constant_values=False)
    H, W = b.shape
    return [p[1 + dy:1 + dy + H, 1 + dx:1 + dx + W] for dy in (-1, 0, 1) for dx in (-1, 0, 1)]


def erode(b):
    return np.logical_and.reduce(_shifts(b))


def dilate(b):
    return np.logical_or.reduce(_shifts(b))


def opening(b):
    return dilate(erode(b))


def pipeline(gauss_out: np.ndarray, bits: int = 8, k: int = 0):
    """Gaussian output (border 0) -> (threshold, binary map, opened map)."""
    t = otsu_threshold(gauss_out[VALID], bits, k)
    b = binarise(gauss_out, t)
    return t, b, opening(b)
