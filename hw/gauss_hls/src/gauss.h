// Streaming 5x5 separable Gaussian (control operator), integer datapath of py/controls_ref.py
// gaussian() (PROPOSAL, not agreed with the team).
#ifndef GAUSS_H
#define GAUSS_H

#include <ap_int.h>
#include <hls_stream.h>

#include "gauss_cfg.h"  // generated per design point: T0, T1, T2 (taps t0 t1 t2 t1 t0), QMODE, QK

#if !defined(T0) || !defined(T1) || !defined(T2) || !defined(QMODE) || !defined(QK)
#error "gauss_cfg.h must define T0, T1, T2, QMODE (0 none, 1 trn, 2 rnd) and QK"
#endif
#if T0 < 0 || T0 > 255 || T1 < 0 || T1 > 255 || T2 < 0 || T2 > 255 || QK < 0 || QK > 8
#error "parameter out of range (taps are 8-bit unsigned, 2 T0 + 2 T1 + T2 <= 288 is assumed below)"
#endif

// Preconditions: 1 <= rows <= MAX_H, 1 <= cols <= MAX_W (assert in C simulation).
const int MAX_W = 1024;
const int MAX_H = 1024;

typedef ap_uint<8> pix_t;

void gauss_hls(hls::stream<pix_t> &in, hls::stream<pix_t> &out, ap_uint<11> rows, ap_uint<11> cols);

#endif
