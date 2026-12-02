"""Exhaustive check of the 11x11 unsigned multipliers through py/eal.py against their library
headers (all 2^22 input pairs): MAE, WCE, EP%, MRE%, WCRE%, MSE, MAE% (= MAE / 2^22), and the
signed mean error (bias), which the library does not report.
Header conventions assumed as verified for the adders: MRE and WCRE exclude inputs whose exact
product is 0. Usage: python mult11_check.py <mult_params.csv>"""
import csv, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "py"))
import eal  # noqa: E402

a, b = np.meshgrid(np.arange(2048, dtype=np.int64), np.arange(2048, dtype=np.int64), indexing="ij")
a, b = a.ravel(), b.ravel(); ex = a * b; nz = ex != 0
fail = 0
for r in csv.DictReader(open(sys.argv[1])):
    o = eal.call(r["circuit"], a, b); e = o - ex; ae = np.abs(e)
    got = dict(MAE=ae.mean(), WCE=ae.max(), EP_PERCENT=100 * np.mean(e != 0),
               MRE_PERCENT=100 * np.mean(ae[nz] / ex[nz]), WCRE_PERCENT=100 * np.max(ae[nz] / ex[nz]),
               MSE=np.mean(e.astype(float) ** 2), MAE_PERCENT=100 * ae.mean() / 2 ** 22)
    ok = True; msg = []
    for k, v in got.items():
        h = float(r[k])
        # header values are rounded: accept agreement to the printed precision (2-3 significant digits)
        tol = max(abs(h) * 0.006, 0.006 if "PERCENT" in k else 0.51)
        good = abs(v - h) <= tol
        ok &= good; msg.append(f"{k} {v:.6g}/{h:g}{'' if good else ' <-- MISMATCH'}")
    fail += 0 if ok else 1
    print(("PASS " if ok else "FAIL ") + f"{r['circuit']}: bias {e.mean():+.2f}; " + "; ".join(msg))
print("\nTOTAL FAILURES:", fail)
sys.exit(1 if fail else 0)
