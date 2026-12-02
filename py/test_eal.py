"""Checks for eal.py (ctypes C models) and arith_ref.sobel(..., adders=...).

1. eal.call reproduces the C harness statistics (results.csv) for all 78 circuits,
   exhaustively and on the Sobel operand pairs (independent wrapper, same C models).
2. arith_ref.sobel with adders equals a naive per-pixel loop that implements the wiring rule
   with Python modulo arithmetic (independent implementation of the wiring).
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

import arith_ref as A
import eal

CHAR = Path(__file__).resolve().parent.parent / "hw" / "evoapprox_characterize"
FAIL = 0


def check(name, cond, info=""):
    global FAIL
    print(("PASS " if cond else "FAIL ") + name + (f"  [{info}]" if info else ""))
    FAIL += 0 if cond else 1


def stats(e, w=None):
    w = np.ones_like(e) if w is None else w
    n = w.sum()
    return dict(n=int(n), er_pct=100 * w[e != 0].sum() / n, bias=(e * w).sum() / n,
                mae=(np.abs(e) * w).sum() / n, err_min=int(e.min()), err_max=int(e.max()))


res = pd.read_csv(CHAR / "results.csv")
res = res[res.hyp != "uns"].set_index(["slot", "circuit", "mode"])
pairs = {s: np.fromfile(CHAR / "pairs" / f"pairs_{s}.bin", dtype=np.int32).reshape(-1, 3).astype(np.int64)
         for s in ("u8", "u12", "s12")}
grid = {"u8": np.arange(256), "u12": np.arange(4096), "s12": np.arange(-2048, 2048)}

bad = []
# Sobel adder slots only: m11 is checked by mult11_check.py, the control slots (u16, m8u, m8s) by
# hw/evoapprox_characterize/ctrl_check.py
adders = {n: c for n, c in eal.circuits().items() if c["slot"] in ("u8", "u12", "s12")}
for name, c in adders.items():
    s = c["slot"]
    g = grid[s]
    a, b = np.meshgrid(g, g, indexing="ij")
    got = {"all": stats(eal.call(name, a, b) - (a + b))}
    pa, pb, pw = pairs[s][:, 0], pairs[s][:, 1], pairs[s][:, 2]
    got["sobel"] = stats(eal.call(name, pa, pb) - (pa + pb), pw)
    for mode, st in got.items():
        ref = res.loc[(s, name, mode)]
        ok = st["n"] == ref.n and st["err_min"] == ref.err_min and st["err_max"] == ref.err_max
        ok &= all(abs(st[k] - ref[k]) <= 5e-6 * max(1, abs(ref[k])) for k in ("er_pct", "bias", "mae"))
        if not ok:
            bad.append((name, mode, st, dict(ref)))
check("eal.call reproduces harness stats for all 78 circuits (exhaustive + Sobel pairs)",
      not bad and len(adders) == 78, f"{len(adders)} circuits, {len(bad)} mismatches")
for x in bad[:5]:
    print("   ", x)

# ---------------------------------------------------------------- 2. Sobel with adders vs naive


def naive(img, T, point, mode, k, adders):
    def f(slot, a, b):
        n = adders.get(slot)
        return a + b if n is None else int(eal.call(n, np.array([a]), np.array([b]))[0])

    def ws(x):  # 12-bit two's complement wiring, written with modulo
        return ((x + 2048) % 4096) - 2048

    def wu(x):
        return x % 4096

    def qf(x):
        if k == 0:
            return x
        if mode == "trn":
            return (x // (1 << k)) * (1 << k)
        return ((x + (1 << (k - 1))) // (1 << k)) * (1 << k)

    H, W = img.shape
    mag = np.zeros((H, W), np.int64)
    for r in range(1, H - 1):
        for c in range(1, W - 1):
            P = [int(img[r + dr, c + dc]) for dr in (-1, 0, 1) for dc in (-1, 0, 1)]
            p1, p2, p3, p4, _, p6, p7, p8, p9 = P
            lx2 = f("u12g", f("u8", p1, p7), 2 * p4)
            rx2 = f("u12g", f("u8", p3, p9), 2 * p6)
            ty2 = f("u12g", f("u8", p1, p3), 2 * p2)
            by2 = f("u12g", f("u8", p7, p9), 2 * p8)
            gx = f("s12", ws(rx2), ws(-lx2))
            gy = f("s12", ws(by2), ws(-ty2))
            if point == "G":
                gx, gy = qf(gx), qf(gy)
            m = f("u12m", wu(abs(gx)), wu(abs(gy)))
            if point == "M":
                m = qf(m)
            mag[r, c] = m
    edge = np.zeros((H, W), np.uint8)
    edge[1:-1, 1:-1] = mag[1:-1, 1:-1] >= T
    return mag, edge


rng = np.random.default_rng(7)
CFGS = [
    ("none", "trn", 0, {"u8": "add8u_8BB"}),
    ("none", "trn", 0, {"u8": "add8u_8LL"}),
    ("M", "trn", 2, {"u12g": "add12u_4M3", "u12m": "add12u_4M3"}),
    ("G", "rnd", 3, {"s12": "add12se_5CX"}),
    ("none", "trn", 0, {"u8": "add8u_88L", "u12g": "add12u_2MB", "u12m": "add12u_04U", "s12": "add12se_529"}),
    ("M", "rnd", 4, {"u8": "add8u_04A", "u12g": "add12u_04U", "u12m": "add12u_2L7", "s12": "add12se_5CX"}),
]
ok_all, total_wraps = True, 0
for point, mode, k, ad in CFGS:
    for trial in range(6):
        H, W = rng.integers(3, 18, size=2)
        img = rng.integers(0, 256, size=(H, W), dtype=np.uint8)
        if trial % 2:
            img = (rng.integers(0, 2, size=(H, W)) * 255).astype(np.uint8)
        out = A.sobel(img, 200, point, mode, k, adders=ad)
        mag, edge = naive(img, 200, point, mode, k, ad)
        ok = np.array_equal(out["mag"], mag) and np.array_equal(out["edge"], edge)
        total_wraps += out["wraps"]
        if not ok:
            print("   mismatch", point, mode, k, ad, H, W)
        ok_all &= ok
check("arith_ref.sobel(adders=...) equals naive per-pixel loop (6 configs x 6 images)", ok_all,
      f"wiring wraps exercised: {total_wraps}")
check("no wiring wrap occurred in these tests", total_wraps == 0)

# ---------------------------------------------------------------- 3. wiring can never wrap
# Supersets of the reachable inputs: u12g first input = any 9-bit u8 output (0..511),
# second = 2p (even 0..510). s12 inputs: first in 0..max(u12g), second in -max(u12g)..0.
cs = eal.circuits()
a, b = np.meshgrid(np.arange(512), np.arange(0, 511, 2), indexing="ij")
u12g_max = max(int(eal.call(n, a, b).max()) for n, c in cs.items() if c["slot"] == "u12")
a, b = np.meshgrid(np.arange(0, u12g_max + 1), np.arange(-u12g_max, 1), indexing="ij")
g_max = max(int(np.abs(eal.call(n, a, b)).max()) for n, c in cs.items() if c["slot"] == "s12")
qg_max = g_max + (1 << 6) - 1  # |q(G)| <= |G| + 2^k - 1 for truncate and round, k <= 6
check("u12g outputs fit the s12 input (<= 2047), all 30 u12 circuits", u12g_max <= 2047, f"max {u12g_max}")
check("|q(G)| fits the u12m input (<= 4095), all 17 s12 circuits, k <= 6", qg_max <= 4095,
      f"max |G| {g_max}, bound {qg_max}")

# exact path: adders={} must equal the exact Sobel, and no wraps
img = rng.integers(0, 256, size=(40, 50), dtype=np.uint8)
e0, e1 = A.sobel(img, 60), A.sobel(img, 60, adders={})
check("exact path unchanged and wrap-free", np.array_equal(e0["mag"], e1["mag"]) and e0["wraps"] == 0)

print("\nTOTAL FAILURES:", FAIL)
sys.exit(1 if FAIL else 0)
