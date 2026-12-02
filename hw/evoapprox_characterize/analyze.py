"""Summarise adder characterisation and find equal-MAE / different-bias pairs.

Usage: python analyze.py <dir>
Reads results.csv (from harness) and lib_params.csv; writes summary.csv and prints Markdown tables.
Only the verified encodings are used: u8/u12 unsigned, s12 two's complement ('tc').
"""
import sys
from pathlib import Path

import pandas as pd


def main(d):
    d = Path(d)
    lib = pd.read_csv(d / "lib_params.csv")
    res = pd.read_csv(d / "results.csv")
    res = res[res.hyp != "uns"]
    a = res[res["mode"] == "all"].set_index(["slot", "circuit"])
    s = res[res["mode"] == "sobel"].set_index(["slot", "circuit"])
    cols = ["er_pct", "bias", "mae", "rmse", "err_min", "err_max"]
    t = a[cols].add_prefix("all_").join(s[cols + ["n"]].add_prefix("sob_"))
    t = t.join(lib.set_index(["slot", "circuit"])[["PDK45_PWR", "PDK45_AREA", "PDK45_DELAY"]])
    t = t.reset_index().sort_values(["slot", "sob_mae"])
    t.to_csv(d / "summary.csv", index=False, float_format="%.4f")

    for slot in ["u8", "u12", "s12"]:
        x = t[t.slot == slot]
        print(f"\n### {slot} ({len(x)} circuits), sorted by MAE on Sobel operands\n")
        print("| Circuit | Area um2 | Power mW | All: bias | All: MAE | Sobel: ER % | Sobel: bias | Sobel: MAE | Sobel: err range |")
        print("| --- | --- | --- | --- | --- | --- | --- | --- | --- |")
        for _, r in x.iterrows():
            print(f"| `{r.circuit}` | {r.PDK45_AREA:g} | {r.PDK45_PWR:g} | {r.all_bias:+.3f} | {r.all_mae:.3f} | "
                  f"{r.sob_er_pct:.1f} | {r.sob_bias:+.3f} | {r.sob_mae:.3f} | [{r.sob_err_min:.0f}, {r.sob_err_max:.0f}] |")

    # Equal-MAE, different-bias pairs on Sobel operands: MAE within 15 %, both MAE > 0,
    # |bias| differs by at least 50 % of the MAE. Ranked by bias gap / MAE.
    print("\n### Candidate equal-MAE, different-bias pairs (Sobel operands)\n")
    print("| Slot | Circuit A | MAE A | bias A | Circuit B | MAE B | bias B | MAE ratio | bias gap / MAE |")
    print("| --- | --- | --- | --- | --- | --- | --- | --- | --- |")
    out = []
    for slot in ["u8", "u12", "s12"]:
        x = t[(t.slot == slot) & (t.sob_mae > 0)].reset_index(drop=True)
        for i in range(len(x)):
            for j in range(i + 1, len(x)):
                p, q = x.loc[i], x.loc[j]
                ratio = max(p.sob_mae, q.sob_mae) / min(p.sob_mae, q.sob_mae)
                m = (p.sob_mae + q.sob_mae) / 2
                gap = abs(p.sob_bias - q.sob_bias) / m
                if ratio <= 1.15 and gap >= 0.5:
                    out.append((slot, p, q, ratio, gap))
    out.sort(key=lambda z: (z[0], -z[4]))
    for slot, p, q, ratio, gap in out:
        print(f"| {slot} | `{p.circuit}` | {p.sob_mae:.3f} | {p.sob_bias:+.3f} | `{q.circuit}` | {q.sob_mae:.3f} | "
              f"{q.sob_bias:+.3f} | {ratio:.3f} | {gap:.2f} |")
    print(f"\n{len(out)} pairs")


if __name__ == "__main__":
    main(sys.argv[1])
