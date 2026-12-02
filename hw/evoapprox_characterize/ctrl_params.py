"""List the EvoApproxLib circuits used by the control operators (Gaussian, DCT) with their header
metrics, into ctrl_params.csv (same columns as lib_params.csv and mult_params.csv).

Families and slots:
  u16 : adders/16_unsigned      (Gaussian horizontal accumulation)
  m8u : multiplers/8x8_unsigned (Gaussian pixel x tap products)
  m8s : multiplers/8x8_signed   (DCT row-pass products)
Circuits are unique by file name; copies in several pareto subsets are checked to differ only in
comment lines (as for the adders and the 11x11 multipliers).
Usage: python ctrl_params.py <evoapproxlib root> <out.csv>"""
import csv
import re
import sys
from pathlib import Path

FAMILIES = {"u16": "adders/16_unsigned", "m8u": "multiplers/8x8_unsigned", "m8s": "multiplers/8x8_signed"}
PARAM_RE = re.compile(r"// ([0-9A-Z_]+)(%)?\s*=\s*([0-9.e+-]+)")   # gen_harness.py regex, plus sign
KEYS = ["MAE_PERCENT", "MAE", "WCE_PERCENT", "WCE", "WCRE_PERCENT", "EP_PERCENT", "MRE_PERCENT", "MSE",
        "PDK45_PWR", "PDK45_AREA", "PDK45_DELAY"]
SIG_RE = re.compile(r"^((?:u?int\d+_t) (\w+)\s*\(([^)]*)\))", re.M)


def main(root, out):
    root = Path(root)
    rows = []
    for slot, fam in FAMILIES.items():
        files = {}
        for f in sorted((root / fam).rglob("*.c")):
            files.setdefault(f.name, []).append(f)
        for name, fs in sorted(files.items()):
            texts = [f.read_text() for f in fs]
            strip = [re.sub(r"(?m)^\*.*$|^/\*\*\*$|^\*\*\*/$", "", t) for t in texts]
            assert all(s == strip[0] for s in strip), f"{name}: copies differ beyond comment lines"
            t = texts[0]
            m = SIG_RE.search(t)
            assert m and m.group(2) == name[:-2], name
            sig = m.group(1).replace(" " + name[:-2], " ")
            r = dict(slot=slot, circuit=name[:-2], file=str(fs[0].relative_to(root)), signature=sig)
            p = {}
            for line in t.splitlines():
                mm = PARAM_RE.match(line)
                if mm:
                    p[mm.group(1) + ("_PERCENT" if mm.group(2) else "")] = mm.group(3)
            r.update({k: p.get(k, "") for k in KEYS})
            rows.append(r)
    with open(out, "w", newline="") as fp:
        w = csv.DictWriter(fp, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    for slot in FAMILIES:
        rs = [r for r in rows if r["slot"] == slot]
        sigs = sorted({r["signature"] for r in rs})
        exact = [r["circuit"] for r in rs if r["MAE"] and float(r["MAE"]) == 0]
        print(f"{slot}: {len(rs)} circuits; signatures {sigs}; MAE 0 in header: {exact}")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
