"""Task metrics for corner detectors. PROPOSAL (metric spec not agreed with the team).

repeatability(p1, pj, H, shape1, shapej, eps): Schmid-style repeatability between image 1 and
  image j of a sequence, with H mapping image-1 pixel coordinates to image-j coordinates.
  - Points are (row, col) arrays; coordinates are converted to (x, y) = (col, row) + offset, where
    `offset` (0 or 1) is the pixel-coordinate origin assumed by H (checked empirically, see
    exp/harris_coords.py).
  - Common region: points of image 1 whose projection lies inside image j, and points of image j
    whose back-projection lies inside image 1.
  - Matches: one-to-one, greedy by increasing distance, between projected image-1 points and
    image-j points closer than eps pixels.
  - repeatability = matches / min(n1_common, nj_common); also returns the counts.
corner_fidelity(p_ref, p, eps): agreement of a design's corners with the exact design's corners
  on the same image: one-to-one greedy matches within eps / len(p_ref) (recall of the exact
  corners) and / len(p) (precision), plus the fraction of exact positions reproduced exactly.
"""
import numpy as np
from scipy.spatial import cKDTree


def load_h(path):
    Hm = np.loadtxt(path)
    assert Hm.shape == (3, 3)
    return Hm


def project(pts_rc, Hm, offset):
    """(row, col) -> projected (x, y) in the other image, both with the given origin offset."""
    xy1 = np.column_stack([pts_rc[:, 1] + offset, pts_rc[:, 0] + offset, np.ones(len(pts_rc))])
    q = xy1 @ Hm.T
    return q[:, :2] / q[:, 2:3]


def inside(xy, shape, offset):
    """Points (x, y) with the given origin inside an image of shape (rows, cols)."""
    x, y = xy[:, 0] - offset, xy[:, 1] - offset
    return (x >= 0) & (x <= shape[1] - 1) & (y >= 0) & (y <= shape[0] - 1)


def greedy_matches(a, b, eps):
    """Number of one-to-one pairs between point sets a, b (N x 2, same units) closer than eps,
    chosen greedily by increasing distance (ties by index)."""
    if len(a) == 0 or len(b) == 0:
        return 0
    pairs = cKDTree(a).query_ball_tree(cKDTree(b), eps)
    cand = [(np.hypot(*(a[i] - b[j])), i, j) for i, js in enumerate(pairs) for j in js]
    cand.sort()
    ua, ub, n = set(), set(), 0
    for d, i, j in cand:
        if d < eps and i not in ua and j not in ub:
            ua.add(i); ub.add(j); n += 1
    return n


def repeatability(p1, pj, Hm, shape1, shapej, eps=1.5, offset=0):
    q1 = project(p1, Hm, offset)                       # image-1 points in image-j coordinates
    keep1 = inside(q1, shapej, offset)
    qj_back = project(pj, np.linalg.inv(Hm), offset)   # image-j points in image-1 coordinates
    keepj = inside(qj_back, shape1, offset)
    a = q1[keep1]
    b = np.column_stack([pj[keepj, 1] + offset, pj[keepj, 0] + offset]).astype(float)
    n1, nj = int(keep1.sum()), int(keepj.sum())
    m = greedy_matches(a, b, eps)
    return dict(rep=m / min(n1, nj) if min(n1, nj) else 0.0, matches=m, n1=n1, nj=nj)


def corner_fidelity(p_ref, p, eps=1.5):
    a, b = p_ref.astype(float), p.astype(float)
    m = greedy_matches(a, b, eps)
    exact = len(set(map(tuple, p_ref)) & set(map(tuple, p)))
    return dict(recall=m / len(p_ref) if len(p_ref) else 1.0, precision=m / len(p) if len(p) else 1.0,
                exact_frac=exact / len(p_ref) if len(p_ref) else 1.0, matches=m)
