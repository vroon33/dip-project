"""Compare computed exhaustive metrics (results.csv) with the library header values (lib_params.csv).

A computed value matches a header value if it rounds to the printed value: |c - h| <= 0.5 * 10^-d,
where d is the number of decimals printed in the header. Prints a summary per slot/hypothesis.
Usage: python compare.py <dir>
"""
import sys
from pathlib import Path

import pandas as pd


def tol(s):
    s = str(s)
    d = len(s.split(".")[1]) if "." in s else 0
    return 0.5 * 10 ** (-d) + 1e-9


def main(d):
    d = Path(d)
    lib = pd.read_csv(d / "lib_params.csv", dtype=str)
    res = pd.read_csv(d / "results.csv")
    allr = res[res["mode"] == "all"].merge(lib, on=["slot", "circuit"], how="left")
    assert allr["MAE"].notna().all()
    checks = {  # computed column -> header key
        "mae": "MAE", "wce": "WCE", "er_pct": "EP_PERCENT", "mse": "MSE",
        "mre_nz_pct": "MRE_PERCENT", "mre_max1_pct": "MRE_PERCENT",
        "wcre_nz_pct": "WCRE_PERCENT", "wcre_max1_pct": "WCRE_PERCENT",
    }
    rows = []
    for _, r in allr.iterrows():
        out = {"slot": r.slot, "circuit": r.circuit, "hyp": r.hyp}
        for c, h in checks.items():
            out[c + "_ok"] = abs(float(r[c]) - float(r[h])) <= tol(r[h])
        rows.append(out)
    ok = pd.DataFrame(rows)
    summ = ok.groupby(["slot", "hyp"]).agg(
        n=("circuit", "size"), **{k: (k, "sum") for k in ok.columns if k.endswith("_ok")})
    pd.set_option("display.width", 200)
    print("Number of circuits whose computed metric rounds to the header value:\n")
    print(summ.to_string())
    # Show every failing circuit for the 4 primary metrics
    prim = ["mae_ok", "wce_ok", "er_pct_ok", "mse_ok"]
    bad = ok[~ok[prim].all(axis=1)].merge(allr, on=["slot", "circuit", "hyp"])
    if len(bad):
        print("\nCircuits failing a primary metric (MAE, WCE, EP, MSE):")
        print(bad[["slot", "circuit", "hyp", "mae", "MAE", "wce", "WCE", "er_pct", "EP_PERCENT",
                   "mse", "MSE"]].to_string(index=False))


if __name__ == "__main__":
    main(sys.argv[1])
