"""Independent checks of arith_ref.py and of every number quoted in the arithmetic spec.

Each check uses a second method (naive loop, OpenCV, exhaustive enumeration, brute force).
Run: python test_arith_ref.py   (prints PASS/FAIL lines and the computed numbers)
"""
import itertools
import sys

import numpy as np

import arith_ref as A

FAIL = 0


def check(name, cond, info=""):
    global FAIL
    print(("PASS " if cond else "FAIL ") + name + (f"  [{info}]" if info else ""))
    if not cond:
        FAIL += 1


rng = np.random.default_rng(12345)

# ---------------------------------------------------------------- 1. Sobel vs naive loop
def sobel_naive(img, T):
    H, W = img.shape
    gx = np.zeros((H, W), np.int64); gy = np.zeros_like(gx); m = np.zeros_like(gx)
    for r in range(1, H - 1):
        for c in range(1, W - 1):
            w = [int(img[r + dr, c + dc]) for dr in (-1, 0, 1) for dc in (-1, 0, 1)]
            p1, p2, p3, p4, p5, p6, p7, p8, p9 = w
            x = (p3 + 2 * p6 + p9) - (p1 + 2 * p4 + p7)
            y = (p7 + 2 * p8 + p9) - (p1 + 2 * p2 + p3)
            gx[r, c], gy[r, c], m[r, c] = x, y, abs(x) + abs(y)
    return gx, gy, m, (m >= T).astype(np.uint8) * (m > -1)


ok = True
for trial in range(20):
    H, W = rng.integers(3, 20, size=2)
    img = rng.integers(0, 256, size=(H, W), dtype=np.uint8)
    if trial == 0:
        img[:] = 0; img[:, W // 2:] = 255
    ref = A.sobel(img, 60)
    gx, gy, m, _ = sobel_naive(img, 60)
    e = np.zeros_like(m, dtype=np.uint8); e[1:-1, 1:-1] = m[1:-1, 1:-1] >= 60
    ok &= np.array_equal(ref["gx"], gx) and np.array_equal(ref["gy"], gy)
    ok &= np.array_equal(ref["mag"], m) and np.array_equal(ref["edge"], e)
check("sobel() equals naive per-pixel loop (20 random images, incl. step edge)", ok)

# ---------------------------------------------------------------- 2. Sobel vs OpenCV
try:
    import cv2
    img = rng.integers(0, 256, size=(64, 80), dtype=np.uint8)
    ref = A.sobel(img, 60)
    cx = cv2.Sobel(img, cv2.CV_64F, 1, 0, ksize=3)
    cy = cv2.Sobel(img, cv2.CV_64F, 0, 1, ksize=3)
    okx = np.array_equal(ref["gx"][1:-1, 1:-1], cx[1:-1, 1:-1].astype(np.int64))
    oky = np.array_equal(ref["gy"][1:-1, 1:-1], cy[1:-1, 1:-1].astype(np.int64))
    check("Gx, Gy equal cv2.Sobel(ksize=3) on the interior (sign convention matches)",
          okx and oky, f"cv2 {cv2.__version__}")
except ImportError:
    check("OpenCV available", False)

# ---------------------------------------------------------------- 3. exact ranges
# Gx, Gy, M are linear/abs of p1..p9 with p in [0,255]; extremes are at corners {0,255}^8
# (p5 has coefficient 0). Enumerate all 256 corners.
best = dict(gx=[10**9, -10**9], gy=[10**9, -10**9], m=[10**9, -10**9])
for bits in itertools.product((0, 255), repeat=8):
    p1, p2, p3, p4, p6, p7, p8, p9 = bits
    x = (p3 + 2 * p6 + p9) - (p1 + 2 * p4 + p7)
    y = (p7 + 2 * p8 + p9) - (p1 + 2 * p2 + p3)
    for key, v in (("gx", x), ("gy", y), ("m", abs(x) + abs(y))):
        best[key][0] = min(best[key][0], v); best[key][1] = max(best[key][1], v)
print("ranges over all corners:", best)
check("Gx range is [-1020, 1020]", best["gx"] == [-1020, 1020])
check("Gy range is [-1020, 1020]", best["gy"] == [-1020, 1020])
check("M range is [0, 1530] (NOT 2040)", best["m"] == [0, 1530])
# |Gx|+|Gy| is convex in p, so its max over the box is at a corner; min 0 at a flat patch.
# Cross-check the max with random interior search (must never exceed 1530).
P = rng.integers(0, 256, size=(2_000_000, 9))
x = (P[:, 2] + 2 * P[:, 5] + P[:, 8]) - (P[:, 0] + 2 * P[:, 3] + P[:, 6])
y = (P[:, 6] + 2 * P[:, 7] + P[:, 8]) - (P[:, 0] + 2 * P[:, 1] + P[:, 2])
check("random 2M windows never exceed the corner bounds",
      np.abs(x).max() <= 1020 and np.abs(y).max() <= 1020 and (np.abs(x) + np.abs(y)).max() <= 1530)


def bits_signed(lo, hi):
    n = 1
    while not (-(1 << (n - 1)) <= lo and hi <= (1 << (n - 1)) - 1):
        n += 1
    return n


def bits_unsigned(hi):
    return max(1, int(hi).bit_length())


print(f"bits: Gx/Gy signed {bits_signed(-1020, 1020)}, M unsigned {bits_unsigned(1530)}")
check("Gx/Gy need 11-bit signed", bits_signed(-1020, 1020) == 11)
check("M needs 11-bit unsigned", bits_unsigned(1530) == 11)

# ---------------------------------------------------------------- 4. quantised ranges, k = 0..6
print("k | trn(G) range | rnd(G) range | trn(M) max | rnd(M) max | bits G trn/rnd | bits M trn/rnd")
gvals = np.arange(-1020, 1021)
mvals = np.arange(0, 1531)
table = []
for k in range(0, 7):
    tg, rg = A.trunc(gvals, k), A.rnd(gvals, k)
    tm, rm = A.trunc(mvals, k), A.rnd(mvals, k)
    row = (k, (tg.min(), tg.max()), (rg.min(), rg.max()), tm.max(), rm.max(),
           (bits_signed(tg.min(), tg.max()), bits_signed(rg.min(), rg.max())),
           (bits_unsigned(tm.max()), bits_unsigned(rm.max())))
    table.append(row)
    print(*row, sep=" | ")
# M from quantised G: |trn(Gx)|+|trn(Gy)| over all corner-reachable pairs is bounded by
# the sum of the individual maxima of |q(G)|; compute that bound per k.
for k in range(0, 7):
    for name, q in A.QUANT.items():
        g = q(gvals, k)
        print(f"k={k} {name}: max |q(G)| = {np.abs(g).max()}")

# ---------------------------------------------------------------- 5. truncation/rounding error stats
# Error e = q(x) - x over one full period of x (all residues equally likely).
print("k | trn mean | rnd mean | trn var | rnd var | (4^k-1)/12")
ok = True
for k in range(1, 7):
    x = np.arange(0, 1 << 12)  # many full periods
    et = A.trunc(x, k) - x; er = A.rnd(x, k) - x
    th_var = (4 ** k - 1) / 12
    print(k, et.mean(), er.mean(), et.var(), er.var(), th_var)
    ok &= np.isclose(et.mean(), -((1 << k) - 1) / 2) and np.isclose(er.mean(), 0.5)
    ok &= np.isclose(et.var(), th_var) and np.isclose(er.var(), th_var)
    # same on negative x (floor shift must behave the same)
    xn = np.arange(-(1 << 12), 0)
    ok &= np.isclose((A.trunc(xn, k) - xn).mean(), -((1 << k) - 1) / 2)
    ok &= np.isclose((A.rnd(xn, k) - xn).mean(), 0.5)
check("trunc mean -(2^k-1)/2, round mean +1/2, both var (4^k-1)/12, for x>=0 and x<0", ok)

# truncation of G before abs: sign-dependent bias on |G|
print("k | mean(|trn(G)|-|G|) for G>0 | for G<0 | rnd G>0 | rnd G<0")
for k in range(1, 4):
    gp = np.arange(1, 1 << 12); gn = -gp
    print(k, (np.abs(A.trunc(gp, k)) - gp).mean(), (np.abs(A.trunc(gn, k)) - gp).mean(),
          (np.abs(A.rnd(gp, k)) - gp).mean(), (np.abs(A.rnd(gn, k)) - gp).mean())

# ---------------------------------------------------------------- 6. Python vs C semantics
check("numpy >> is floor for negatives", (np.array([-5, -4, -1]) >> 2).tolist() == [-2, -1, -1])
check("int(x / 2**k) differs (truncates toward zero)", int(-5 / 4) == -1 and (-5 >> 2) == -2)

# ---------------------------------------------------------------- 7. CSD
ok = True
for n in range(-4096, 4097):
    d = A.csd_digits(n)
    ok &= sum(di << i for i, di in enumerate(d)) == n
    ok &= all(not (d[i] and d[i + 1]) for i in range(len(d) - 1))
    ok &= all(di in (-1, 0, 1) for di in d)
check("csd_digits reconstructs n, digits in {-1,0,1}, no adjacent nonzeros (|n|<=4096)", ok)

# brute-force minimum weight over ALL signed-digit strings of length 12 (3^12 = 531441)
L = 12
digs = np.array(list(itertools.product((-1, 0, 1), repeat=L)), dtype=np.int64)
vals = digs @ (1 << np.arange(L, dtype=np.int64))
wts = (digs != 0).sum(1)
minw = {}
for v, w in zip(vals.tolist(), wts.tolist()):
    if v not in minw or w < minw[v]:
        minw[v] = w
ok = all(A.csd_count(n) == minw[n] for n in range(-1500, 1501))
check("csd_count equals brute-force minimum signed-digit weight for |n|<=1500", ok)

examples = {1: 1, 2: 1, 3: 2, 4: 1, 7: 2, 10: 2, 11: 3, 13: 3, 15: 2, 16: 1, 21: 3, 23: 3}
got = {n: A.csd_count(n) for n in examples}
print("csd counts:", got, " digits(7)=", A.csd_digits(7), " digits(10)=", A.csd_digits(10),
      " digits(3)=", A.csd_digits(3))
check("CSD example counts (1,2,3,4,7,10,11,13,15,16,21,23)", got == examples)

# csd_quantise vs brute force over the integer grid
ok = True
for c in np.concatenate([rng.uniform(-300, 300, 3000), np.arange(-50, 50, 0.5)]):
    for N in (1, 2, 3, 4):
        cands = [n for n in range(-1500, 1501) if minw[n] <= N]
        best = min(cands, key=lambda n: (abs(n - c), abs(n)))
        ok &= A.csd_quantise(float(c), N) == best
check("csd_quantise equals brute force (nearest, ties toward zero), N=1..4, 3200 values", ok)
print("csd_quantise examples: 11 ->", [A.csd_quantise(11, N) for N in (1, 2, 3)],
      " 10 ->", [A.csd_quantise(10, N) for N in (1, 2)],
      " 6 (tie 4/8 at N=1) ->", A.csd_quantise(6, 1), " 12 (tie 8/16) ->", A.csd_quantise(12, 1))

# ---------------------------------------------------------------- 8. grayscale
rgb = rng.integers(0, 256, size=(256, 256, 3), dtype=np.uint8)
y = A.to_gray(rgb)
yf = 0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2]
d = y.astype(float) - yf
print(f"to_gray vs float BT.601: max |diff| = {np.abs(d).max():.3f}")
try:
    import cv2
    yc = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    dc = y.astype(int) - yc.astype(int)
    print(f"to_gray vs cv2 RGB2GRAY: max |diff| = {np.abs(dc).max()}, "
          f"fraction differing = {(dc != 0).mean():.4f}")
    yc2 = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    check("cv2 RGB2GRAY deterministic across two calls", np.array_equal(yc, yc2))
except ImportError:
    pass
check("to_gray within 1 grey level of float BT.601", np.abs(d).max() <= 1.0)

print("\nTOTAL FAILURES:", FAIL)
sys.exit(1 if FAIL else 0)
