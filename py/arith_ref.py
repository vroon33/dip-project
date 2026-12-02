"""Reference implementation of the PROPOSED arithmetic spec (specs/arithmetic-spec.md).

Status: proposal, not agreed by the team. Everything here is integer arithmetic on numpy
int32/int64 arrays, so it is bit-exact and independent of library versions.

Conventions
-----------
- 3x3 window pixels p1..p9 in row-major order, p1 = top-left, p5 = centre.
- Gx = right column - left column, Gy = bottom row - top row (taps 1, 2, 1).
- Only the valid interior is computed; the 1-pixel output border is 0.
- Truncate k bits: floor shift then restore scale, ((x >> k) << k).
- Round k bits: half up, (((x + (1 << (k-1))) >> k) << k).
- Edge decision: E = (M >= T).
"""
from __future__ import annotations

import numpy as np

# ---------------------------------------------------------------- grayscale
# Proposed integer BT.601-style luma with 8-bit weights that sum to 256.
GRAY_W = (77, 150, 29)  # R, G, B
assert sum(GRAY_W) == 256


def to_gray(rgb: np.ndarray) -> np.ndarray:
    """uint8 HxWx3 RGB -> uint8 HxW. Y = (77 R + 150 G + 29 B + 128) >> 8."""
    if rgb.dtype != np.uint8:
        raise TypeError(f"to_gray expects uint8 input, got {rgb.dtype}")
    if rgb.ndim == 2:
        return rgb.copy()
    if rgb.ndim != 3 or rgb.shape[2] != 3:
        raise ValueError(f"to_gray expects HxW or HxWx3, got shape {rgb.shape}")
    r, g, b = (rgb[..., i].astype(np.int32) for i in range(3))
    y = (GRAY_W[0] * r + GRAY_W[1] * g + GRAY_W[2] * b + 128) >> 8
    return y.astype(np.uint8)


# ---------------------------------------------------------------- quantisers
def trunc(x, k: int):
    """Drop k LSBs by floor (arithmetic shift), keep the original scale."""
    if k == 0:
        return x
    return (x >> k) << k


def rnd(x, k: int):
    """Drop k LSBs by rounding half up, keep the original scale."""
    if k == 0:
        return x
    return ((x + (1 << (k - 1))) >> k) << k


QUANT = {"trn": trunc, "rnd": rnd}


# ---------------------------------------------------------------- Sobel
def wrap_u(x, bits: int):
    """Keep the low `bits` bits (unsigned wiring into a narrower input)."""
    return x & ((1 << bits) - 1)


def wrap_s(x, bits: int):
    """Keep the low `bits` bits, read as two's complement (signed wiring into a narrower input)."""
    x = x & ((1 << bits) - 1)
    return np.where(x >= (1 << (bits - 1)), x - (1 << bits), x)


SLOTS = ("u8", "u12g", "u12m", "s12")


def sobel(img: np.ndarray, T: int, point: str = "none", mode: str = "trn", k: int = 0,
          adders: dict | None = None):
    """Integer Sobel per the proposed spec.

    point : 'none' (exact), 'M' (quantise the magnitude), 'G' (quantise Gx and Gy before abs).
    adders: optional {slot: circuit name} for slots u8, u12g (the "+2p" sums), u12m (magnitude
            sum), s12 (the differences). Missing slots use exact '+'. Circuits run through eal.py.
    Wiring rule (PROPOSAL): each adder input takes the low bits of its source in the adder's
    input format (u8: 8 bits, u12: 12 bits unsigned, s12: 12 bits two's complement). With exact
    adders no wiring ever changes a value (ranges in spec section 3.1).
    Returns dict with int64 arrays gx, gy, mag, uint8 edge (all HxW, border = 0) and
    'wraps': number of interior values changed by the wiring rule.
    """
    if point not in ("none", "M", "G"):
        raise ValueError(point)
    adders = dict(adders or {})
    assert set(adders) <= set(SLOTS), adders
    if adders:
        import eal  # local import: only needed with approximate adders

    def add(slot, a, b):
        name = adders.get(slot)
        return a + b if name is None else eal.call(name, a, b)

    wraps = 0

    def wired_s12(x):
        nonlocal wraps
        y = wrap_s(x, 12); wraps += int(np.count_nonzero(y != x)); return y

    def wired_u12(x):
        nonlocal wraps
        y = wrap_u(x, 12); wraps += int(np.count_nonzero(y != x)); return y

    p = img.astype(np.int64)
    H, W = p.shape
    # window views on the interior (rows 1..H-2, cols 1..W-2)
    p1, p2, p3 = p[0:H-2, 0:W-2], p[0:H-2, 1:W-1], p[0:H-2, 2:W]
    p4, p6 = p[1:H-1, 0:W-2], p[1:H-1, 2:W]
    p7, p8, p9 = p[2:H, 0:W-2], p[2:H, 1:W-1], p[2:H, 2:W]
    lx, rx = add("u8", p1, p7), add("u8", p3, p9)          # u8 outputs <= 9 bits, fit u12 inputs
    ty, by = add("u8", p1, p3), add("u8", p7, p9)
    lx2, rx2 = add("u12g", lx, 2 * p4), add("u12g", rx, 2 * p6)
    ty2, by2 = add("u12g", ty, 2 * p2), add("u12g", by, 2 * p8)
    gx = add("s12", wired_s12(rx2), wired_s12(-lx2))
    gy = add("s12", wired_s12(by2), wired_s12(-ty2))
    q = QUANT[mode]
    if point == "G":
        gx, gy = q(gx, k), q(gy, k)
    m = add("u12m", wired_u12(np.abs(gx)), wired_u12(np.abs(gy)))
    if point == "M":
        m = q(m, k)
    out = {name: np.zeros((H, W), np.int64) for name in ("gx", "gy", "mag")}
    out["wraps"] = wraps
    out["gx"][1:-1, 1:-1] = gx
    out["gy"][1:-1, 1:-1] = gy
    out["mag"][1:-1, 1:-1] = m
    edge = np.zeros((H, W), np.uint8)
    edge[1:-1, 1:-1] = (m >= T)
    out["edge"] = edge
    return out


# ---------------------------------------------------------------- CSD
def csd_digits(n: int) -> list[int]:
    """Canonical signed digit (non-adjacent form) of integer n, LSB first, digits in {-1,0,1}."""
    digits = []
    while n != 0:
        if n & 1:
            d = 2 - (n & 3)  # +1 if n mod 4 == 1, -1 if n mod 4 == 3
            n -= d
        else:
            d = 0
        digits.append(d)
        n >>= 1
    return digits


def csd_count(n: int) -> int:
    """Number of nonzero CSD digits of n."""
    return sum(1 for d in csd_digits(n) if d)


def csd_quantise(c: float, N: int, search: int = 1 << 16) -> int:
    """Integer nearest to c with at most N nonzero CSD digits; ties toward zero."""
    base = int(np.floor(c))
    best = None
    for off in range(0, search):
        for cand in (base - off, base + 1 + off):
            if csd_count(cand) <= N:
                key = (abs(cand - c), abs(cand))  # nearest, then toward zero
                if best is None or key < best[0]:
                    best = (key, cand)
        if best is not None and best[0][0] < off:
            break
    if best is None:
        raise ValueError("no candidate found")
    return best[1]
