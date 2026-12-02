"""Hand-computable checks for metrics.py."""
import sys

import numpy as np

import metrics as M

FAIL = 0


def check(name, cond, info=""):
    global FAIL
    print(("PASS " if cond else "FAIL ") + name + (f"  [{info}]" if info else ""))
    FAIL += 0 if cond else 1


a = np.zeros((50, 60), bool); a[20, 5:45] = True          # 40-pixel horizontal line
check("FOM identical = 1", M.pratt_fom(a, a) == 1.0)
b = np.roll(a, 1, axis=0)                                  # shifted by 1 px
check("FOM line shifted 1 px = 1/(1+1/9) = 0.9", abs(M.pratt_fom(a, b) - 0.9) < 1e-12, M.pratt_fom(a, b))
c = np.roll(a, 3, axis=0)                                  # shifted by 3 px: 1/(1+1) = 0.5
check("FOM line shifted 3 px = 0.5", abs(M.pratt_fom(a, c) - 0.5) < 1e-12, M.pratt_fom(a, c))
h = a.copy(); h[20, 25:45] = False                         # half the line detected exactly
check("FOM half detected = 20/40 = 0.5 (normalised by max(N_I, N_D))", abs(M.pratt_fom(a, h) - 0.5) < 1e-12)
e = a | np.roll(a, 1, axis=0)                              # line + parallel 1-px copy (80 detected)
want = (40 * 1 + 40 * 0.9) / 80
check("FOM doubled line = (40 + 40*0.9)/80 = 0.95", abs(M.pratt_fom(a, e) - want) < 1e-12, M.pratt_fom(a, e))
check("FOM empty/empty = 1, empty ideal = 0", M.pratt_fom(np.zeros_like(a), np.zeros_like(a)) == 1.0
      and M.pratt_fom(np.zeros_like(a), a) == 0.0)
want_rev = (20 + sum(1 / (1 + d * d / 9) for d in range(1, 21))) / 40   # extra pixels 1..20 px past the end
check("FOM with roles swapped = (20 + sum_{d=1..20} 1/(1+d^2/9))/40 (asymmetric)",
      abs(M.pratt_fom(h, a) - want_rev) < 1e-12 and abs(want_rev - 0.5) > 0.01, (M.pratt_fom(h, a), want_rev))

x = np.zeros((10, 10)); y = x.copy(); y[0, 0] = 255
want = 10 * np.log10(255 ** 2 / (255 ** 2 / 100))
check("PSNR one pixel off by 255 in 100 = 20 dB", abs(M.psnr(x, y, 255) - want) < 1e-9 and abs(want - 20) < 1e-9)
check("PSNR identical = inf", M.psnr(x, x, 255) == float("inf"))
check("pixel P/R/F", M.pixel_prf(a, h) == (1.0, 0.5, 2 * 0.5 / 1.5))
p, r, f = M.bsds_prf(b, [a])                               # 1-px shift within tolerance (diag 78 -> 0.59 px)
check("BSDS P/R of 1-px shift with 0.59-px tolerance: nothing matches", p == 0 and r == 0, (p, r))
big = np.zeros((300, 300), bool); big[150, 20:280] = True  # diag 424 -> tolerance 3.18 px
p, r, f = M.bsds_prf(np.roll(big, 2, axis=0), [big])
check("BSDS P/R of 2-px shift with 3.18-px tolerance: all match", p == 1 and r == 1, (p, r))
print("\nTOTAL FAILURES:", FAIL)
sys.exit(1 if FAIL else 0)
