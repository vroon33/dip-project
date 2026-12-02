"""Metrics for the PSNR-vs-task study (Sobel part). PROPOSAL until the metric spec is agreed.

Field metrics (what hardware papers report):
  psnr(ref, test, data_range), ssim(ref, test, data_range)  -- skimage implementations.
Task metrics for binary edge maps:
  pratt_fom(ideal, detected, alpha=1/9)
      FOM = 1/max(N_I, N_D) * sum_{detected i} 1 / (1 + alpha * d_i^2),
      d_i = Euclidean distance (pixels) from detected pixel i to the nearest ideal edge pixel.
      Definition as used in e.g. arXiv:1608.00279 and CVIPtools; Abdou & Pratt (1979) itself was
      not checked. Conventions here: both maps empty -> 1.0; ideal empty, detected not -> 0.0.
  pixel_prf(ref, test)  -- exact pixel agreement (no tolerance)
  bsds_prf(test, refs)  -- BSDS boundary matching (bsds_bench.py), tolerance 0.0075 * diagonal,
      thinning on, against one or more reference maps.
"""
from __future__ import annotations

import numpy as np
from scipy.ndimage import distance_transform_edt
from skimage.metrics import peak_signal_noise_ratio, structural_similarity

import bsds_bench


def psnr(ref, test, data_range: float) -> float:
    ref = np.asarray(ref, np.float64); test = np.asarray(test, np.float64)
    if np.array_equal(ref, test):
        return float("inf")
    return float(peak_signal_noise_ratio(ref, test, data_range=data_range))


def ssim(ref, test, data_range: float) -> float:
    return float(structural_similarity(np.asarray(ref, np.float64), np.asarray(test, np.float64),
                                       data_range=data_range))


def pratt_fom(ideal, detected, alpha: float = 1 / 9) -> float:
    ideal = np.asarray(ideal) != 0
    detected = np.asarray(detected) != 0
    n_i, n_d = int(ideal.sum()), int(detected.sum())
    if n_i == 0 and n_d == 0:
        return 1.0
    if n_i == 0:
        return 0.0
    d = distance_transform_edt(~ideal)  # distance of every pixel to the nearest ideal pixel
    return float(np.sum(1.0 / (1.0 + alpha * d[detected] ** 2)) / max(n_i, n_d))


def pixel_prf(ref, test):
    ref = np.asarray(ref) != 0; test = np.asarray(test) != 0
    tp = int((ref & test).sum())
    p = tp / test.sum() if test.sum() else 1.0
    r = tp / ref.sum() if ref.sum() else 1.0
    f = 2 * p * r / (p + r) if (p + r) else 0.0
    return p, r, f


def bsds_prf(test, refs, max_dist: float = 0.0075, thin: bool = True):
    """Precision/recall/F of a binary map against one or more reference boundary maps (BSDS protocol)."""
    if isinstance(refs, np.ndarray):
        refs = [refs]
    refs = [np.asarray(r) != 0 for r in refs]
    _, cR, sR, cP, sP = bsds_bench.eval_bdry_image(np.asarray(test, np.float64) != 0, refs,
                                                   thresholds=[0.5], max_dist=max_dist, thinpb=thin)
    r = cR[0] / sR[0] if sR[0] else 1.0
    p = cP[0] / sP[0] if sP[0] else 1.0
    f = 2 * p * r / (p + r) if (p + r) else 0.0
    return float(p), float(r), float(f)
