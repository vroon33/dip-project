// Streaming Harris corner response + 3x3 non-maximum suppression, integer datapath of
// py/harris_ref.py (PROPOSAL, not agreed with the team).
#ifndef HARRIS_H
#define HARRIS_H

#include <ap_int.h>
#include <hls_stream.h>

#include "harris_cfg.h"  // generated per design point: KN, KK (k = KN / 2^KK), SHIFT

#if !defined(KN) || !defined(KK) || !defined(SHIFT)
#error "harris_cfg.h must define KN, KK and SHIFT"
#endif
#if KK < 0 || KK > 10 || KN < 0 || KN > 64 || SHIFT < 0 || SHIFT > 9
#error "parameter out of range (see py/harris_ref.py)"
#endif

// Preconditions: 1 <= rows <= MAX_H, 1 <= cols <= MAX_W (assert in C simulation).
const int MAX_W = 1024;
const int MAX_H = 1024;

typedef ap_uint<8> pix_t;   // input pixel
typedef ap_int<64> r_t;     // Harris response R = 2^KK (det - k tr^2); |R| < 2^63 (harris_ref.py)
typedef ap_uint<1> flag_t;  // 3x3 local maximum with R > 0 (tie rule of harris_ref.nms_candidates)

void harris_hls(hls::stream<pix_t> &in, hls::stream<r_t> &r_out, hls::stream<flag_t> &f_out,
                ap_uint<11> rows, ap_uint<11> cols);

#endif
