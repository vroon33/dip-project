// 8x8 block DCT (control operator), integer datapath of py/controls_ref.py dct8() (PROPOSAL, not
// agreed with the team). Input: one block row (8 pixels) per word; output: one block column
// (8 coefficients Z[0..7][u]) per word, u = 0..7.
#ifndef DCT_H
#define DCT_H

#include <ap_int.h>
#include <hls_stream.h>

#include "dct_cfg.h"  // generated per design point: DCT_D (8x8 matrix initialiser), QMODE, QK

#if !defined(QMODE) || !defined(QK)
#error "dct_cfg.h must define DCT_D, QMODE (1 trn, 2 rnd) and QK"
#endif
#if QK < 0 || QK > 6 || (QMODE != 1 && QMODE != 2)
#error "parameter out of range"
#endif

typedef ap_uint<64> row_t;    // pixel x of the row at bits 8x+7..8x
typedef ap_uint<128> col_t;   // coefficient Z[v][u] at bits 16v+15..16v (two's complement)

void dct_hls(hls::stream<row_t> &in, hls::stream<col_t> &out, ap_uint<16> nblocks);

#endif
