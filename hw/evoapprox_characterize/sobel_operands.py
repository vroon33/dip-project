"""Collect the operand pairs that each adder slot of the Sobel datapath sees on real images.

Datapath (from specs/arithmetic-spec.md), pixels p1..p9 in row-major order of the 3x3 window:

    Gx = (p3 + 2*p6 + p9) - (p1 + 2*p4 + p7)
    Gy = (p7 + 2*p8 + p9) - (p1 + 2*p2 + p3)
    M  = |Gx| + |Gy|

Adder slots:
    u8  : the four first-stage pixel-pair sums        (p1+p7, p3+p9, p1+p3, p7+p9)
    u12 : the four "+2*p" sums and the magnitude sum   (L+2p4, R+2p6, T+2p2, B+2p8, |Gx|+|Gy|)
    s12 : the two signed differences                   (Rx + (-Lx), Ry + (-Ly))

Writes one binary file per slot: int32 triples (a, b, count), deduplicated.
Usage: python sobel_operands.py <out_dir>
"""
import sys
from pathlib import Path

import cv2
import numpy as np
import skimage.data as skd

GRAY = ["camera", "coins", "moon", "page", "text", "grass", "gravel", "brick"]
COLOR = ["astronaut", "coffee", "chelsea", "rocket"]


def test_images():
    for name in GRAY:
        yield name, getattr(skd, name)()
    for name in COLOR:
        yield name, cv2.cvtColor(getattr(skd, name)(), cv2.COLOR_RGB2GRAY)


def window(img):
    """Return p1..p9 as int32 arrays over the valid (interior) region."""
    x = img.astype(np.int32)
    h, w = x.shape
    return [x[r:h - 2 + r, c:w - 2 + c] for r in range(3) for c in range(3)]


def slot_pairs(img):
    p1, p2, p3, p4, p5, p6, p7, p8, p9 = window(img)
    u8 = [(p1, p7), (p3, p9), (p1, p3), (p7, p9)]
    lx, rx = p1 + p7, p3 + p9
    ty, by = p1 + p3, p7 + p9
    lx2, rx2 = lx + 2 * p4, rx + 2 * p6
    ty2, by2 = ty + 2 * p2, by + 2 * p8
    gx, gy = rx2 - lx2, by2 - ty2
    u12 = [(lx, 2 * p4), (rx, 2 * p6), (ty, 2 * p2), (by, 2 * p8), (np.abs(gx), np.abs(gy))]
    s12 = [(rx2, -lx2), (by2, -ty2)]
    return {"u8": u8, "u12": u12, "s12": s12}


def main(out_dir):
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    acc = {"u8": [], "u12": [], "s12": []}
    for name, img in test_images():
        assert img.ndim == 2 and img.dtype == np.uint8, (name, img.shape, img.dtype)
        print(f"image {name}: {img.shape} {img.dtype}")
        for slot, pairs in slot_pairs(img).items():
            for a, b in pairs:
                acc[slot].append(np.stack([a.ravel(), b.ravel()], axis=1))
    for slot, chunks in acc.items():
        allp = np.concatenate(chunks)
        uniq, counts = np.unique(allp, axis=0, return_counts=True)
        trip = np.concatenate([uniq, counts[:, None]], axis=1).astype(np.int32)
        trip.tofile(out / f"pairs_{slot}.bin")
        print(f"{slot}: {len(allp):,} operand pairs, {len(uniq):,} unique, "
              f"a in [{uniq[:, 0].min()}, {uniq[:, 0].max()}], b in [{uniq[:, 1].min()}, {uniq[:, 1].max()}]")


if __name__ == "__main__":
    main(sys.argv[1])
