// Streaming 3x3 Sobel, integer datapath per specs/arithmetic-spec.md (PROPOSAL).
#ifndef SOBEL_H
#define SOBEL_H

#include <ap_int.h>
#include <hls_stream.h>

#include "sobel_cfg.h"  // generated per design point: Q_POINT, Q_MODE, Q_K

// Q_POINT: 0 = exact, 1 = quantise M, 2 = quantise Gx and Gy before abs()
// Q_MODE : 0 = truncate (floor), 1 = round half up
// Q_K    : number of LSBs dropped (0..6); round needs Q_K >= 1
#if !defined(Q_POINT) || !defined(Q_MODE) || !defined(Q_K)
#error "sobel_cfg.h must define Q_POINT, Q_MODE and Q_K"
#endif
#if Q_MODE == 1 && Q_K < 1 && Q_POINT != 0
#error "round needs Q_K >= 1"
#endif
#if Q_K < 0 || Q_K > 6
#error "Q_K must be in 0..6"
#endif

// Preconditions: 1 <= rows <= MAX_H, 1 <= cols <= MAX_W (checked by assert in C simulation).
const int MAX_W = 1024;  // maximum image width (line-buffer depth)
const int MAX_H = 1024;  // maximum image height (loop trip count only)

typedef ap_uint<8> pix_t;    // input pixel
// M: full u12-adder output width. Exact max 1530; max after quantising G is 1600 (< 2^11).
// With any EvoApproxLib circuit, M <= 3109 and q(M) <= 3172 (< 2^13; logs, 2026-11-05).
typedef ap_uint<13> mag_t;
typedef ap_uint<1> edge_t;   // E = (M >= T)

void sobel_hls(hls::stream<pix_t> &in, hls::stream<mag_t> &mag_out,
               hls::stream<edge_t> &edge_out, ap_uint<11> rows, ap_uint<11> cols,
               ap_uint<12> T);

#endif
