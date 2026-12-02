"""List the EvoApproxLib 11x11 unsigned multipliers (unique by file name) with their header
metrics, into mult_params.csv (same columns as lib_params.csv; slot 'm11').
Copies of a circuit in several pareto subsets are checked to differ only in comment lines.
Usage: python mult11_params.py <evoapproxlib root> <out.csv>"""
import csv, re, sys
from pathlib import Path
root = Path(sys.argv[1]); fam = root / "multiplers" / "11x11_unsigned"
files = {}
for f in sorted(fam.rglob("*.c")):
    files.setdefault(f.name, []).append(f)
keys = ["MAE_PERCENT", "MAE", "WCE_PERCENT", "WCE", "WCRE_PERCENT", "EP_PERCENT", "MRE_PERCENT", "MSE",
        "PDK45_PWR", "PDK45_AREA", "PDK45_DELAY"]
pat = {"MAE_PERCENT": r"MAE% = ([\d.e+-]+)", "MAE": r"MAE = ([\d.e+-]+)", "WCE_PERCENT": r"WCE% = ([\d.e+-]+)",
       "WCE": r"WCE = ([\d.e+-]+)", "WCRE_PERCENT": r"WCRE% = ([\d.e+-]+)", "EP_PERCENT": r"EP% = ([\d.e+-]+)",
       "MRE_PERCENT": r"MRE% = ([\d.e+-]+)", "MSE": r"MSE = ([\d.e+-]+)", "PDK45_PWR": r"PDK45_PWR = ([\d.e+-]+)",
       "PDK45_AREA": r"PDK45_AREA = ([\d.e+-]+)", "PDK45_DELAY": r"PDK45_DELAY = ([\d.e+-]+)"}
rows = []
for name, fs in sorted(files.items()):
    texts = [f.read_text() for f in fs]
    strip = [re.sub(r"(?m)^\*.*$|^/\*\*\*$|^\*\*\*/$", "", t) for t in texts]
    assert all(s == strip[0] for s in strip), f"{name}: copies differ beyond comment lines"
    t = texts[0]
    sig = re.search(r"^(uint\d+_t \w+\([^)]*\))", t, re.M).group(1)
    r = dict(slot="m11", circuit=name[:-2], file=str(fs[0].relative_to(root)),
             signature=sig.replace(" " + name[:-2], " "))
    for k in keys:
        m = re.search(pat[k], t); r[k] = m.group(1) if m else ""
    rows.append(r)
with open(sys.argv[2], "w", newline="") as fp:
    w = csv.DictWriter(fp, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
print(len(rows), "circuits:", [r["circuit"] for r in rows])
