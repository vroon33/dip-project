"""Python port of the BSDS500 boundary benchmark (BSR/bench/benchmarks/*.m and source/match.cc).

Matching (correspond): same objective as the official matchEdgeMaps:
  - pixels p in map1, q in map2 may match only if |p - q| <= maxDist * diag (Euclidean, pixels);
  - a match costs rint(100 * |p - q|); an unmatched pixel costs a large outlier penalty.
  With the official costs the optimum maximises the number of matches, then minimises the summed
  rounded distance. The official code approximates this with a randomly sparsified CSA
  assignment (seeded from the time of day); here it is solved exactly with
  scipy.sparse.csgraph.min_weight_full_bipartite_matching. Validated against the reference
  outputs shipped with the benchmark (see test_bsds_bench.py).
Thinning: MATLAB bwmorph(bmap,'thin',inf) -> skimage.morphology.thin (same cited algorithm;
  equivalence checked only through the reference outputs).
"""
from __future__ import annotations

import numpy as np
import scipy.io
from scipy.sparse import coo_array
from scipy.sparse.csgraph import min_weight_full_bipartite_matching
from skimage.morphology import thin

MULT = 100  # official 'multiplier'


def correspond(bmap1: np.ndarray, bmap2: np.ndarray, max_dist: float = 0.0075):
    """Return boolean arrays (matched1, matched2): which pixels of each map are matched."""
    b1, b2 = np.asarray(bmap1) != 0, np.asarray(bmap2) != 0
    assert b1.shape == b2.shape
    H, W = b1.shape
    md = max_dist * np.sqrt(H * H + W * W)
    r = int(np.ceil(md))
    offs = [(u, v) for v in range(-r, r + 1) for u in range(-r, r + 1) if u * u + v * v <= md * md]
    y1, x1 = np.nonzero(b1)
    idx2 = -np.ones((H, W), np.int64)
    y2, x2 = np.nonzero(b2)
    idx2[y2, x2] = np.arange(len(y2))
    ei, ej, ew = [], [], []
    for u, v in offs:
        yy, xx = y1 + v, x1 + u
        ok = (yy >= 0) & (yy < H) & (xx >= 0) & (xx < W)
        cand = np.where(ok)[0]
        j = idx2[yy[cand], xx[cand]]
        hit = j >= 0
        ei.append(cand[hit]); ej.append(j[hit])
        ew.append(np.full(hit.sum(), int(np.rint(np.sqrt(u * u + v * v) * MULT)), np.int64))
    m1 = np.zeros((H, W), bool); m2 = np.zeros((H, W), bool)
    if not ei or sum(len(a) for a in ei) == 0:
        return m1, m2
    ei, ej, ew = np.concatenate(ei), np.concatenate(ej), np.concatenate(ew)
    # keep only matchable pixels (as the official code does)
    a_nodes, a_inv = np.unique(ei, return_inverse=True)
    b_nodes, b_inv = np.unique(ej, return_inverse=True)
    n1, n2 = len(a_nodes), len(b_nodes)
    ow = 10 * (MULT * int(np.ceil(md)) + 1) * (n1 + n2 + 1)  # > any total of real edge costs
    # rows: A (n1) + Bdummy (n2); cols: B (n2) + Adummy (n1). All weights shifted by +1 (> 0).
    rows = np.concatenate([a_inv, np.arange(n1), n1 + np.arange(n2), n1 + b_inv])
    cols = np.concatenate([b_inv, n2 + np.arange(n1), np.arange(n2), n2 + a_inv])
    wts = np.concatenate([ew + 1, np.full(n1, ow + 1), np.full(n2, ow + 1), np.ones(len(ei), np.int64)])
    G = coo_array((wts.astype(np.float64), (rows, cols)), shape=(n1 + n2, n1 + n2)).tocsr()
    ri, ci = min_weight_full_bipartite_matching(G)
    real = (ri < n1) & (ci < n2)
    pa, pb = a_nodes[ri[real]], b_nodes[ci[real]]
    m1[y1[pa], x1[pa]] = True
    m2[y2[pb], x2[pb]] = True
    return m1, m2


def load_gt(path) -> list[np.ndarray]:
    """Boundaries of every human segmentation in a BSDS groundTruth .mat file."""
    g = scipy.io.loadmat(path)["groundTruth"]
    return [np.asarray(g[0, i]["Boundaries"][0, 0]) != 0 for i in range(g.shape[1])]


def eval_bdry_image(pb: np.ndarray, gts: list[np.ndarray], nthresh: int = 99, max_dist: float = 0.0075,
                    thinpb: bool = True, thresholds=None):
    """Port of evaluation_bdry_image.m for a soft/hard boundary map pb in [0, 1].

    Returns thresh, cntR, sumR, cntP, sumP (arrays of length nthresh).
    """
    thresh = (np.linspace(1 / (nthresh + 1), 1 - 1 / (nthresh + 1), nthresh)
              if thresholds is None else np.asarray(thresholds, float))
    cntR = np.zeros(len(thresh)); sumR = np.zeros(len(thresh))
    cntP = np.zeros(len(thresh)); sumP = np.zeros(len(thresh))
    for t, th in enumerate(thresh):
        bmap = pb >= th
        if thinpb:
            bmap = thin(bmap)
        accP = np.zeros(bmap.shape, bool)
        for g in gts:
            m1, m2 = correspond(bmap, g, max_dist)
            accP |= m1
            sumR[t] += g.sum()
            cntR[t] += m2.sum()
        sumP[t] += bmap.sum()
        cntP[t] += accP.sum()
    return thresh, cntR, sumR, cntP, sumP


def fmeasure(r, p):
    r, p = np.asarray(r, float), np.asarray(p, float)
    return 2 * p * r / (p + r + ((p + r) == 0))


def max_f(thresh, R, P):
    """Port of maxF in collect_eval_bdry.m (linear interpolation between thresholds)."""
    bestT, bestR, bestP = thresh[0], R[0], P[0]
    bestF = float(fmeasure(R[0], P[0]))
    d = np.linspace(0, 1, 100)  # MATLAB linspace(0,1) has 100 points
    for i in range(1, len(thresh)):
        t = thresh[i] * d + thresh[i - 1] * (1 - d)
        r = R[i] * d + R[i - 1] * (1 - d)
        p = P[i] * d + P[i - 1] * (1 - d)
        f = fmeasure(r, p)
        for k in range(len(d)):  # strict '>' in order, as in MATLAB
            if f[k] > bestF:
                bestT, bestR, bestP, bestF = t[k], r[k], p[k], float(f[k])
    return bestT, bestR, bestP, bestF


def collect(per_image):
    """Port of collect_eval_bdry.m. per_image: list of (thresh, cntR, sumR, cntP, sumP).

    Returns dict with ODS (bestT, bestR, bestP, bestF), OIS (R_max, P_max, F_max), AP (Area_PR),
    and the per-image best scores.
    """
    thresh = per_image[0][0]
    tot = np.zeros((4, len(thresh)))
    mx = np.zeros(4)
    scores = []
    for i, (th, cR, sR, cP, sP) in enumerate(per_image):
        R = cR / (sR + (sR == 0)); P = cP / (sP + (sP == 0)); F = fmeasure(R, P)
        scores.append((i + 1, *max_f(th, R, P)))
        tot += np.vstack([cR, sR, cP, sP])
        k = int(np.flatnonzero(F == F.max())[0])
        mx += np.array([cR[k], sR[k], cP[k], sP[k]])
    R = tot[0] / (tot[1] + (tot[1] == 0)); P = tot[2] / (tot[3] + (tot[3] == 0))
    bestT, bestR, bestP, bestF = max_f(thresh, R, P)
    R_max = mx[0] / (mx[1] + (mx[1] == 0)); P_max = mx[2] / (mx[3] + (mx[3] == 0))
    F_max = float(fmeasure(R_max, P_max))
    Ru, indR = np.unique(R, return_index=True)  # MATLAB unique: sorted; index of LAST occurrence
    # MATLAB [C,ia]=unique(A) returns the last occurrence by default in old versions and the
    # first in R2013a+; the benchmark predates that change. Use last occurrence (legacy).
    last = {v: k for k, v in enumerate(R)}
    Pu = np.array([P[last[v]] for v in Ru])
    Ri = np.arange(0, 1.0000001, 0.01)
    if len(Ru) > 1:
        Pi = np.interp(Ri, Ru, Pu, left=np.nan, right=np.nan)
        Pi[np.isnan(Pi)] = 0
        area = float(Pi.sum() * 0.01)
    else:
        area = 0.0
    return dict(thresh=thresh, R=R, P=P, F=fmeasure(R, P), ODS=(bestT, bestR, bestP, bestF),
                OIS=(R_max, P_max, F_max), AP=area, scores=scores)
