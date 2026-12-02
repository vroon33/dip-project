"""Bit-exact references of the two field-valued CONTROL operators: Gaussian smoothing and the 8x8 DCT.
PROPOSAL: datapaths, approximation axes and task metrics are not agreed with the team.

Gaussian (5-tap separable, sigma = 1)
  Exact taps G_TAPS = (14, 62, 104, 62, 14), Q8, sum 256: round(256 g) is (14, 63, 103, 63, 14) with
  sum 257, so the centre pair was adjusted symmetrically to restore unity DC gain (smallest squared
  tap error among symmetric sum-256 choices).
  1. horizontal: products P_i = p[c+i-2] * t_i through slot m8u (a = pixel, b = tap), then the adder
     tree h = ((P0 + P4) + (P1 + P3)) + P2 through slot u16 (inputs <= 65280 for the exact taps)
  2. optional point quantisation of h: trn_k or rnd_k (k LSBs dropped, scale kept, arith_ref)
  3. vertical: v = sum_j t_j * q[r+j-2], exact
  4. out = clip((v + 2^15) >> 16, 0, 255); valid region rows/cols 2..H-3, border 0
  CSD axis: every tap replaced by csd_quantise(t, N) of the exact integer tap (N = 1, 2; N >= 3 is
  exact). Not renormalised (spec section 8.4), so the DC gain changes.

DCT (8x8 block DCT-II, orthonormal scale, as JPEG)
  Exact matrix D_EXACT = round(256 C), C[u, x] = c_u cos((2x + 1) u pi / 16), c_0 = sqrt(1/8),
  c_u = 1/2; entries in [-126, 126] (signed 8-bit). Input X = p - 128 (signed 8-bit).
  1. row pass: Y[r, u] = sum_x D[u, x] X[r, x]; products through slot m8s (a = pixel, b = coefficient)
  2. intermediate: y = Q(Y, 8 + k) >> 8 with Q = rnd (exact: k = 0) or trn, k = 0..6 extra bits
  3. column pass: Z[v, u] = sum_r D[v, r] y[r, u], exact; out = (Z + 128) >> 8
  CSD axis: every matrix entry replaced by csd_quantise(d, N) of the exact integer entry (N = 1..3).
  Images are cropped to a multiple of 8 in both directions (top-left aligned).

Task metrics
  Gaussian: denoising. Input = clip(round(clean + N(0, 10^2)), 0, 255) with a per-image seed; the
  design's output on it is compared with the clean image (PSNR, SSIM) over the valid region.
  DCT: JPEG-style rate-distortion. Coefficients quantised with the standard luminance table
  (ITU-T T.81 Annex K) scaled to quality Q by the IJG rule, round half away from zero; rate =
  zeroth-order entropy of the quantised coefficients per frequency position, pooled over the blocks
  of the image, in bits per pixel; reconstruction with the exact float orthonormal IDCT, +128,
  rounded and clipped; distortion = PSNR against the original (cropped) image.
"""
from __future__ import annotations

import numpy as np

import arith_ref as A
import eal

G_TAPS = (14, 62, 104, 62, 14)
assert sum(G_TAPS) == 256


def gauss_taps(csd: int | None = None) -> tuple[int, ...]:
    return G_TAPS if csd is None else tuple(A.csd_quantise(t, csd) for t in G_TAPS)


def gaussian(img: np.ndarray, csd: int | None = None, mode: str = "rnd", k: int = 0,
             mult: str | None = None, adder: str | None = None):
    """Returns (out uint8 HxW, info dict). One approximation at a time is expected."""
    t = gauss_taps(csd)
    p = img.astype(np.int64)
    H, W = p.shape
    assert H >= 5 and W >= 5
    cols = [p[:, i:W - 4 + i] for i in range(5)]          # p[:, c + i - 2] for c = 2..W-3
    if mult:
        assert csd is None and max(t) <= 255
        P = [eal.call(mult, cols[i], np.int64(t[i])) for i in range(5)]
    else:
        P = [cols[i] * t[i] for i in range(5)]

    def add(a, b):
        if adder:
            assert csd is None
            return eal.call(adder, a, b)
        return a + b
    h = add(add(add(P[0], P[4]), add(P[1], P[3])), P[2])  # H x (W-4)
    q = A.QUANT[mode](h, k)
    v = sum(t[j] * q[j:H - 4 + j, :] for j in range(5))  # (H-4) x (W-4)
    o = np.clip((v + (1 << 15)) >> 16, 0, 255)
    out = np.zeros((H, W), np.uint8)
    out[2:H - 2, 2:W - 2] = o
    return out, dict(h_max=int(h.max()), h_min=int(h.min()), clipped=int((((v + (1 << 15)) >> 16) > 255).sum()))


VALID_G = (slice(2, -2), slice(2, -2))


def dct_float_matrix() -> np.ndarray:
    u, x = np.meshgrid(np.arange(8), np.arange(8), indexing="ij")
    c = np.where(u == 0, np.sqrt(1 / 8), 0.5)
    return c * np.cos((2 * x + 1) * u * np.pi / 16)


D_EXACT = np.round(256 * dct_float_matrix()).astype(np.int64)


def dct_matrix(csd: int | None = None) -> np.ndarray:
    if csd is None:
        return D_EXACT.copy()
    return np.vectorize(lambda d: A.csd_quantise(int(d), csd))(D_EXACT).astype(np.int64)


def blocks(img: np.ndarray) -> np.ndarray:
    """uint8 HxW -> (nb, 8, 8) int64 level-shifted blocks, image cropped to multiples of 8."""
    H, W = (img.shape[0] // 8) * 8, (img.shape[1] // 8) * 8
    x = img[:H, :W].astype(np.int64) - 128
    return x.reshape(H // 8, 8, W // 8, 8).transpose(0, 2, 1, 3).reshape(-1, 8, 8)


def unblocks(b: np.ndarray, H: int, W: int) -> np.ndarray:
    return b.reshape(H // 8, W // 8, 8, 8).transpose(0, 2, 1, 3).reshape(H, W)


def dct8(img: np.ndarray, csd: int | None = None, mode: str = "rnd", k: int = 0, mult: str | None = None):
    """Integer 8x8 DCT of every block. Returns (Z (nb, 8, 8) int64 coefficients, info)."""
    D = dct_matrix(csd)
    X = blocks(img)                                        # (nb, r, x)
    if mult:
        assert csd is None and np.abs(D).max() <= 127
        Y = np.zeros(X.shape, np.int64)
        for u in range(8):
            Y[:, :, u] = sum(eal.call(mult, X[:, :, x], np.int64(D[u, x])) for x in range(8))
    else:
        Y = np.einsum("nrx,ux->nru", X, D)                 # Y[n, r, u]
    y = A.QUANT[mode](Y, 8 + k) >> 8
    Z = np.einsum("vr,nru->nvu", D, y)
    return (Z + 128) >> 8, dict(Y_absmax=int(np.abs(Y).max()), y_absmax=int(np.abs(y).max()))


# ---------------------------------------------------------------- JPEG-style rate-distortion
STD_LUMA = np.array([
    [16, 11, 10, 16, 24, 40, 51, 61], [12, 12, 14, 19, 26, 58, 60, 55],
    [14, 13, 16, 24, 40, 57, 69, 56], [14, 17, 22, 29, 51, 87, 80, 62],
    [18, 22, 37, 56, 68, 109, 103, 77], [24, 35, 55, 64, 81, 104, 113, 92],
    [49, 64, 78, 87, 103, 121, 120, 101], [72, 92, 95, 98, 112, 100, 103, 99]], np.int64)


def qtable(Q: int) -> np.ndarray:
    """IJG scaling of the standard luminance table (libjpeg jcparam.c, baseline: clamp to 1..255)."""
    assert 1 <= Q <= 100
    s = 5000 // Q if Q < 50 else 200 - 2 * Q
    return np.clip((STD_LUMA * s + 50) // 100, 1, 255)


def quantise(Z: np.ndarray, T: np.ndarray) -> np.ndarray:
    """Round half away from zero of Z / T (integers, exact)."""
    a = np.abs(Z)
    q = (2 * a + T) // (2 * T)
    return np.sign(Z) * q


def entropy_bpp(qc: np.ndarray) -> float:
    """Zeroth-order entropy of the quantised coefficients per frequency position, bits per pixel."""
    nb = qc.shape[0]
    bits = 0.0
    for v in range(8):
        for u in range(8):
            _, cnt = np.unique(qc[:, v, u], return_counts=True)
            pr = cnt / nb
            bits += float(-(pr * np.log2(pr)).sum()) * nb
    return bits / (nb * 64)


def reconstruct(qc: np.ndarray, T: np.ndarray, H: int, W: int) -> np.ndarray:
    C = dct_float_matrix()
    Zr = (qc * T).astype(np.float64)
    x = np.einsum("vr,nvu,ux->nrx", C, Zr, C)              # C^T Z C per block
    return np.clip(np.round(unblocks(x, H, W) + 128), 0, 255).astype(np.uint8)


def rd_point(img: np.ndarray, Z: np.ndarray, Q: int) -> tuple[float, float]:
    """(bits per pixel, PSNR of the reconstruction against the cropped original) at quality Q."""
    H, W = (img.shape[0] // 8) * 8, (img.shape[1] // 8) * 8
    T = qtable(Q)
    qc = quantise(Z, T)
    rec = reconstruct(qc, T, H, W)
    mse = np.mean((rec.astype(np.float64) - img[:H, :W]) ** 2)
    return entropy_bpp(qc), (10 * np.log10(255 ** 2 / mse) if mse else np.inf)


MIN_OVERLAP = 0.5   # added 2026-11-06 after a 2-image smoke test showed exploding extrapolations


def bd_rate(r1, p1, r2, p2) -> float:
    """Bjontegaard delta rate (%) of curve 2 against curve 1: cubic fit of log10(rate) as a function
    of PSNR, integrated over the overlapping PSNR range. Negative = curve 2 needs fewer bits.
    Undefined (returns +inf, i.e. 'worse than any margin') when the overlapping PSNR range is shorter
    than MIN_OVERLAP of curve 1's PSNR range: then the fit extrapolates and the value is meaningless."""
    l1, l2 = np.log10(r1), np.log10(r2)
    f1, f2 = np.polyfit(p1, l1, 3), np.polyfit(p2, l2, 3)
    lo, hi = max(min(p1), min(p2)), min(max(p1), max(p2))
    if hi - lo < MIN_OVERLAP * (max(p1) - min(p1)):
        return float("inf")
    i1, i2 = np.polyint(f1), np.polyint(f2)
    d = ((np.polyval(i2, hi) - np.polyval(i2, lo)) - (np.polyval(i1, hi) - np.polyval(i1, lo))) / (hi - lo)
    return float((10 ** d - 1) * 100)


def bd_psnr(r1, p1, r2, p2) -> float:
    """Bjontegaard delta PSNR (dB) of curve 2 against curve 1 over the overlapping log-rate range."""
    l1, l2 = np.log10(r1), np.log10(r2)
    f1, f2 = np.polyfit(l1, p1, 3), np.polyfit(l2, p2, 3)
    lo, hi = max(min(l1), min(l2)), min(max(l1), max(l2))
    i1, i2 = np.polyint(f1), np.polyint(f2)
    return float(((np.polyval(i2, hi) - np.polyval(i2, lo)) - (np.polyval(i1, hi) - np.polyval(i1, lo))) / (hi - lo))
