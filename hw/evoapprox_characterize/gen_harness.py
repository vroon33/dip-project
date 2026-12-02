"""Generate harness.c (calls every unique EvoApproxLib adder model) and lib_params.csv.

Usage: python gen_harness.py <evoapproxlib_root> <out_dir>

Dedup by file name is safe: copies of the same name in different pareto_* subsets differ only
in the comment line naming the subset (checked 2026-11-05 for all three families).
"""
import csv
import re
import sys
from pathlib import Path

FAMILIES = {"u8": "8_unsigned", "u12": "12_unsigned", "s12": "12_signed_extended"}
# Same regex as evoapproxlib/make_cython.py get_params(), plus capture of the raw string.
PARAM_RE = re.compile(r"// ([0-9A-Z_]+)(%)?\s*=\s*([0-9.e]+)")
KEYS = ["MAE_PERCENT", "MAE", "WCE_PERCENT", "WCE", "WCRE_PERCENT", "EP_PERCENT",
        "MRE_PERCENT", "MSE", "PDK45_PWR", "PDK45_AREA", "PDK45_DELAY"]


def params(path):
    out = {}
    for line in path.read_text().splitlines():
        m = PARAM_RE.match(line)
        if m:
            name = m.group(1) + ("_PERCENT" if m.group(2) else "")
            out[name] = m.group(3)
    return out


def main(root, out_dir):
    root, out = Path(root), Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    rows, includes, table, wrappers = [], [], [], []
    for slot, fam in FAMILIES.items():
        files = {}
        for p in sorted((root / "adders" / fam).glob("*/*.c")):
            files.setdefault(p.stem, p)
        for name, p in sorted(files.items()):
            src = p.read_text()
            # Two signature forms exist (checked): uint64_t f(uint64_t a, uint64_t b) and
            # (11 add8u models) uint16_t f(uint8_t a, uint8_t b). add12se: (const uint64_t B, const uint64_t A).
            sig = re.search(r"(uint\d+_t)\s+" + re.escape(name) + r"\s*\(([^)]*)\)", src)
            assert sig, f"no signature for {name} in {p}"
            ptypes = [re.sub(r"\b(const)\b", "", q).split()[0] for q in sig.group(2).split(",")]
            assert len(ptypes) == 2 and all(t.startswith("uint") for t in ptypes), (name, ptypes)
            wrappers.append(f"static uint64_t w_{name}(uint64_t a, uint64_t b) "
                            f"{{ return (uint64_t){name}(({ptypes[0]})a, ({ptypes[1]})b); }}")
            prm = params(p)
            missing = [k for k in KEYS if k not in prm]
            assert not missing, (name, missing)
            rows.append({"slot": slot, "circuit": name, "file": str(p.relative_to(root)),
                         "signature": f"{sig.group(1)} ({sig.group(2).strip()})", **prm})
            includes.append(f'#include "{p.resolve()}"')
            table.append(f'  {{"{slot}", "{name}", w_{name}}},')
    with open(out / "lib_params.csv", "w", newline="") as fp:
        w = csv.DictWriter(fp, fieldnames=["slot", "circuit", "file", "signature"] + KEYS)
        w.writeheader(); w.writerows(rows)
    body = (out / "harness_main.c.in").read_text() if (out / "harness_main.c.in").exists() else None
    assert body, "harness_main.c.in missing"
    with open(out / "harness.c", "w") as fp:
        fp.write("#include <stdint.h>\n#include <stdlib.h>\n")
        fp.write("\n".join(includes) + "\n\n")
        fp.write("\n".join(wrappers) + "\n\n")
        fp.write("typedef uint64_t (*fn_t)(uint64_t, uint64_t);\n")
        fp.write("typedef struct { const char *slot, *name; fn_t f; } circ_t;\n")
        fp.write("static const circ_t CIRCS[] = {\n" + "\n".join(table) + "\n};\n")
        fp.write(f"static const int NCIRC = {len(table)};\n\n")
        fp.write(body)
    counts = {s: sum(r["slot"] == s for r in rows) for s in FAMILIES}
    print("circuits per slot:", counts, " total:", len(rows))
    sigs = {(r["slot"], r["signature"]) for r in rows}
    for s in sorted(sigs):
        print("signature form:", s)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
