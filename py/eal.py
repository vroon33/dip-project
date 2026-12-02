"""EvoApproxLib adder C models for Python, via ctypes (the same .c files the HLS kernel includes).

Encodings (verified against the library headers for all 78 circuits, see
hw/evoapprox_characterize/README.md):
  add8u_* : a, b unsigned 8-bit  -> 9-bit unsigned sum
  add12u_*: a, b unsigned 12-bit -> 13-bit unsigned sum
  add12se_*: a, b 12-bit two's complement -> 13-bit two's complement sum
  mul11u_* : a, b unsigned 11-bit -> 22-bit unsigned product (slot 'm11'; verified exhaustively
             against the headers by hw/evoapprox_characterize/mult11_check.py)
  Control operators (hw/evoapprox_characterize/ctrl_params.csv; checked exhaustively by
  hw/evoapprox_characterize/ctrl_check.py):
  add16u_* : a, b unsigned 16-bit -> 17-bit unsigned sum (slot 'u16')
  mul8u_*  : a, b unsigned 8-bit  -> 16-bit unsigned product (slot 'm8u')
  mul8s_*  : a, b 8-bit two's complement -> 16-bit two's complement product (slot 'm8s'); the C
             models are declared either int16_t(int8_t, int8_t) or uint16_t(uint8_t, uint8_t), so
             the low byte of each input is passed and the low 16 output bits are decoded
Every circuit is called as f(first, second) = f(a, b) with a = first C parameter.

The shared library is built on first use into py/_eal_build/ (needs gcc; run on a compute node).
"""
from __future__ import annotations

import ctypes
import os
import csv
import hashlib
import subprocess
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
# EvoApproxLib clone (https://github.com/ehw-fit/evoapproxlib, commit ec28be8). Override with
# the EVOAPPROXLIB environment variable; the default is <project>/../deps/evoapproxlib.
LIB_ROOT = Path(os.environ.get("EVOAPPROXLIB", HERE.parent.parent / "deps" / "evoapproxlib"))
PARAMS = HERE.parent / "hw" / "evoapprox_characterize" / "lib_params.csv"
MPARAMS = HERE.parent / "hw" / "evoapprox_characterize" / "mult_params.csv"
CPARAMS = HERE.parent / "hw" / "evoapprox_characterize" / "ctrl_params.csv"
# slot -> (input range lo, hi, output mask, signed output)
SLOTS = {"u8": (0, 255, 0x1FF, False), "u12": (0, 4095, 0x1FFF, False), "s12": (-2048, 2047, 0x1FFF, True),
         "m11": (0, 2047, 0x3FFFFF, False), "u16": (0, 65535, 0x1FFFF, False), "m8u": (0, 255, 0xFFFF, False),
         "m8s": (-128, 127, 0xFFFF, True)}
BUILD = HERE / "_eal_build"

_lib = None
_circuits: dict[str, dict] = {}


def circuits() -> dict[str, dict]:
    """name -> {'slot': one of SLOTS, 'file': absolute path to the .c model}"""
    if not _circuits:
        for params in (PARAMS, MPARAMS, CPARAMS):
            with open(params) as fp:
                for r in csv.DictReader(fp):
                    assert r["circuit"] not in _circuits
                    _circuits[r["circuit"]] = {"slot": r["slot"], "file": str(LIB_ROOT / r["file"])}
    return _circuits


def _build():
    BUILD.mkdir(exist_ok=True)
    cs = circuits()
    src = ["#include <stdint.h>", "#include <stddef.h>"]
    src += [f'#include "{c["file"]}"' for c in cs.values()]
    for name, c in cs.items():
        if c["slot"] == "m8s":   # low byte in, low 16 bits out (two's complement, decoded in call())
            body = f"o[i] = (uint64_t)(uint16_t){name}((uint8_t)a[i], (uint8_t)b[i]);"
        else:
            body = f"o[i] = (uint64_t){name}(a[i], b[i]);"
        src.append(f"void v_{name}(const uint64_t *a, const uint64_t *b, uint64_t *o, size_t n) "
                   f"{{ for (size_t i = 0; i < n; i++) {body} }}")
    text = "\n".join(src) + "\n"
    tag = hashlib.sha1(text.encode()).hexdigest()[:12]
    so = BUILD / f"libeal_{tag}.so"
    if not so.exists():
        c = BUILD / f"eal_{tag}.c"
        c.write_text(text)
        subprocess.run(["gcc", "-O2", "-std=c99", "-w", "-shared", "-fPIC", "-o", str(so), str(c)], check=True)
    return ctypes.CDLL(str(so))


def call(name: str, a, b) -> np.ndarray:
    """Evaluate circuit `name` element-wise on integer arrays a, b; returns the decoded int64 result.

    For add12se, a and b are signed values; only their low 12 bits are passed (two's complement).
    """
    global _lib
    if _lib is None:
        _lib = _build()
    slot = circuits()[name]["slot"]
    a = np.asarray(a, dtype=np.int64)
    b = np.asarray(b, dtype=np.int64)
    shape = np.broadcast(a, b).shape
    a = np.ascontiguousarray(np.broadcast_to(a, shape)).ravel()
    b = np.ascontiguousarray(np.broadcast_to(b, shape)).ravel()
    lo, hi_in, mask, signed = SLOTS[slot]
    assert a.min(initial=0) >= lo and a.max(initial=0) <= hi_in and b.min(initial=0) >= lo and b.max(initial=0) <= hi_in, \
        f"{name}: input outside slot {slot} range [{lo}, {hi_in}]"
    if slot == "s12":
        ua, ub = (a & 0xFFF).astype(np.uint64), (b & 0xFFF).astype(np.uint64)
    elif slot == "m8s":
        ua, ub = (a & 0xFF).astype(np.uint64), (b & 0xFF).astype(np.uint64)
    else:
        ua, ub = a.astype(np.uint64), b.astype(np.uint64)
    o = np.empty(a.size, dtype=np.uint64)
    p = ctypes.POINTER(ctypes.c_uint64)
    getattr(_lib, f"v_{name}")(ua.ctypes.data_as(p), ub.ctypes.data_as(p), o.ctypes.data_as(p),
                               ctypes.c_size_t(a.size))
    hi = int(np.count_nonzero(o & ~np.uint64(mask)))
    assert hi == 0, f"{name}: {hi} outputs have bits above the documented width"
    r = (o & np.uint64(mask)).astype(np.int64)
    if signed:   # two's complement of the output width (13 bits for s12, 16 bits for m8s)
        half = (mask + 1) // 2
        r = np.where(r >= half, r - (mask + 1), r)
    return r.reshape(shape)
