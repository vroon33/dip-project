"""Exhaustive check of the control-operator circuits (ctrl_params.csv) against their library headers:
MAE, WCE, EP%, MRE%, WCRE%, MSE, MAE%, plus the signed mean error (bias), which the library does
not report.
  m8u, m8s : all 2^16 input pairs, through py/eal.py (the same C models and decoding as the sweeps)
  u16      : all 2^32 input pairs, in a generated C program (OpenMP), with the same decoding as
             py/eal.py (17-bit unsigned sum)
Conventions as verified for the adders and 11x11 multipliers: MRE and WCRE exclude inputs whose exact
result is 0; relative errors use |exact|. MAE% denominators: the candidates 2^(output bits) and
2^(output bits - 1) are both tested, and the one that matches is reported.
Usage: python ctrl_check.py <ctrl_params.csv> <work dir for the C program> [n_threads]"""
import csv
import os
import subprocess
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "py"))
import eal  # noqa: E402

OUTBITS = {"u16": 17, "m8u": 16, "m8s": 16}
KEYS = ["MAE", "WCE", "EP_PERCENT", "MRE_PERCENT", "WCRE_PERCENT", "MSE"]


def metrics_py(name, slot):
    if slot == "m8u":
        v = np.arange(256, dtype=np.int64)
    else:
        v = np.arange(-128, 128, dtype=np.int64)
    a, b = np.meshgrid(v, v, indexing="ij")
    a, b = a.ravel(), b.ravel()
    ex = a * b
    o = eal.call(name, a, b)
    e = o - ex
    ae = np.abs(e)
    nz = ex != 0
    return dict(MAE=ae.mean(), WCE=ae.max(), EP_PERCENT=100 * np.mean(e != 0),
                MRE_PERCENT=100 * np.mean(ae[nz] / np.abs(ex[nz])), WCRE_PERCENT=100 * np.max(ae[nz] / np.abs(ex[nz])),
                MSE=np.mean(e.astype(float) ** 2), BIAS=e.mean(), N=e.size)


C_MAIN = r"""
#include <stdio.h>
#include <stdint.h>
#include <math.h>
#include <omp.h>
%INCLUDES%
typedef uint64_t (*fn)(uint64_t, uint64_t);
static void run(const char *name, fn f) {
  double sum_e = 0, sum_ae = 0, sum_e2 = 0, sum_re = 0; long double dummy = 0;
  uint64_t n_ne = 0, n_nz = 0, wce = 0; double wcre = 0;
  #pragma omp parallel for reduction(+:sum_e,sum_ae,sum_e2,sum_re,n_ne,n_nz) reduction(max:wce,wcre) schedule(static)
  for (int64_t a = 0; a < 65536; a++) {
    int64_t se = 0, sae = 0; double se2 = 0, sre = 0; uint64_t ne = 0, nz = 0, w = 0; double wr = 0;
    for (int64_t b = 0; b < 65536; b++) {
      uint64_t raw = f((uint64_t)a, (uint64_t)b);
      int64_t o = (int64_t)(raw & 0x1FFFFull);
      if (raw >> 17) { printf("HIGHBITS %s %lld %lld\n", name, (long long)a, (long long)b); }
      int64_t ex = a + b, e = o - ex, ae = e < 0 ? -e : e;
      se += e; sae += ae; se2 += (double)e * (double)e; ne += (e != 0);
      if ((uint64_t)ae > w) w = (uint64_t)ae;
      if (ex) { double r = (double)ae / (double)ex; sre += r; nz++; if (r > wr) wr = r; }
    }
    sum_e += (double)se; sum_ae += (double)sae; sum_e2 += se2; sum_re += sre; n_ne += ne; n_nz += nz;
    if (w > wce) wce = w; if (wr > wcre) wcre = wr;
  }
  (void)dummy;
  double N = 4294967296.0;
  printf("%s,%.10g,%.10g,%llu,%.10g,%.10g,%.10g,%.10g\n", name, sum_e / N, sum_ae / N, (unsigned long long)wce,
         100.0 * (double)n_ne / N, 100.0 * sum_re / (double)n_nz, 100.0 * wcre, sum_e2 / N);
}
int main(void) {
%CALLS%
  return 0;
}
"""


def metrics_u16(rows, wd, threads):
    wd = Path(wd)
    wd.mkdir(parents=True, exist_ok=True)
    inc = "\n".join(f'#include "{eal.LIB_ROOT / r["file"]}"' for r in rows)
    calls = "\n".join(f'  run("{r["circuit"]}", (fn){r["circuit"]});' for r in rows)
    src = wd / "u16_check.c"
    src.write_text(C_MAIN.replace("%INCLUDES%", inc).replace("%CALLS%", calls))
    exe = wd / "u16_check"
    subprocess.run(["gcc", "-O2", "-std=gnu99", "-w", "-fopenmp", "-o", str(exe), str(src), "-lm"], check=True)
    out = subprocess.run([str(exe)], check=True, capture_output=True, text=True,
                         env={**os.environ, "OMP_NUM_THREADS": str(threads)}).stdout
    res = {}
    for line in out.splitlines():
        assert not line.startswith("HIGHBITS"), line
        n, bias, mae, wce, ep, mre, wcre, mse = line.split(",")
        res[n] = dict(BIAS=float(bias), MAE=float(mae), WCE=float(wce), EP_PERCENT=float(ep), MRE_PERCENT=float(mre),
                      WCRE_PERCENT=float(wcre), MSE=float(mse), N=2 ** 32)
    return res


def main(params, wd, threads=8):
    rows = list(csv.DictReader(open(params)))
    got = {r["circuit"]: metrics_py(r["circuit"], r["slot"]) for r in rows if r["slot"] in ("m8u", "m8s")}
    got.update(metrics_u16([r for r in rows if r["slot"] == "u16"], wd, threads))
    fail = 0
    denom_ok = {}
    for r in rows:
        g = got[r["circuit"]]
        ok, msg = True, []
        for k in KEYS:
            if r[k] == "":
                continue
            h = float(r[k])
            tol = max(abs(h) * 0.006, 0.006 if "PERCENT" in k else 0.51)   # as mult11_check.py
            good = abs(g[k] - h) <= tol
            ok &= good
            msg.append(f"{k} {g[k]:.6g}/{h:g}{'' if good else ' <-- MISMATCH'}")
        if r["MAE_PERCENT"] != "":
            h = float(r["MAE_PERCENT"])
            for d in (OUTBITS[r["slot"]], OUTBITS[r["slot"]] - 1):
                v = 100 * g["MAE"] / 2 ** d
                denom_ok.setdefault((r["slot"], d), []).append(abs(v - h) <= max(abs(h) * 0.006, 0.006))
        fail += 0 if ok else 1
        print(("PASS " if ok else "FAIL ") + f"{r['slot']} {r['circuit']}: bias {g['BIAS']:+.3f} (n = {g['N']}); "
              + "; ".join(msg))
    print()
    for (slot, d), v in sorted(denom_ok.items()):
        print(f"MAE% = MAE / 2^{d} matches the header for {sum(v)} of {len(v)} {slot} circuits")
    print("\nTOTAL FAILURES:", fail)
    return fail


if __name__ == "__main__":
    sys.exit(1 if main(sys.argv[1], sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else 8) else 0)
