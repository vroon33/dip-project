// Streaming binarise + 3x3 erosion + 3x3 dilation, one pixel per clock.
// Iteration (r, c), r < rows + 2, c < cols + 2:
//   stage A: b(r, c) = (pixel > t) on the valid region, else 0 (also 0 outside the image)
//   stage B: e(r-1, c-1) = AND of b over the 3x3 window (0 if the centre lies outside the image)
//   stage C: o(r-2, c-2) = OR of e over the 3x3 window; written for r, c >= 2
// Neighbours outside the image are 0 (line-buffer reads are gated on the row, windows are cleared
// at the start of every row), as scipy binary_opening with border_value = 0.
#include "open.h"

#ifndef __SYNTHESIS__
#include <cassert>
#endif

void open_hls(hls::stream<pix_t> &in, hls::stream<bit_t> &out, ap_uint<11> rows, ap_uint<11> cols, ap_int<10> t) {
#ifndef __SYNTHESIS__
    assert(rows >= 1 && rows <= MAX_H && cols >= 1 && cols <= MAX_W);
#endif
    static bit_t lb0[MAX_W], lb1[MAX_W];   // b of rows r-2, r-1
    static bit_t le0[MAX_W], le1[MAX_W];   // e of rows r-3, r-2
    bit_t bw[3][3], ew[3][3];
#pragma HLS ARRAY_PARTITION variable = bw complete dim = 0
#pragma HLS ARRAY_PARTITION variable = ew complete dim = 0
row:
    for (ap_uint<12> r = 0; r < rows + 2; r++) {
    col:
        for (ap_uint<12> c = 0; c < cols + 2; c++) {
#pragma HLS PIPELINE II = 1
#pragma HLS LOOP_TRIPCOUNT min = 1 max = 1026
            if (c == 0) {
                for (int i = 0; i < 3; i++)
                    for (int j = 0; j < 3; j++) { bw[i][j] = 0; ew[i][j] = 0; }
            }
            // stage A
            bit_t b = 0;
            if (r < rows && c < cols) {
                pix_t p = in.read();
                bool valid = r >= 2 && r + 2 < rows && c >= 2 && c + 2 < cols;
                b = (valid && (ap_int<10>)p > t) ? 1 : 0;
            }
            bit_t b0 = 0, b1 = 0;
            if (c < cols) {
                if (r >= 2) b0 = lb0[c];
                if (r >= 1) b1 = lb1[c];
                lb0[c] = b1;   // (only read again for r >= 2, after row r-1 wrote it)
                lb1[c] = b;
            }
            for (int i = 0; i < 3; i++) { bw[i][0] = bw[i][1]; bw[i][1] = bw[i][2]; }
            bw[0][2] = b0; bw[1][2] = b1; bw[2][2] = b;
            // stage B: centre (r-1, c-1)
            bit_t e = 0;
            if (r >= 1 && c >= 1 && r - 1 < rows && c - 1 < cols) {
                e = 1;
                for (int i = 0; i < 3; i++)
                    for (int j = 0; j < 3; j++) e &= bw[i][j];
            }
            bit_t e0 = 0, e1 = 0;
            if (c >= 1 && c - 1 < cols) {
                ap_uint<11> ce = c - 1;
                if (r >= 3) e0 = le0[ce];
                if (r >= 2) e1 = le1[ce];
                le0[ce] = e1;
                le1[ce] = e;
            }
            for (int i = 0; i < 3; i++) { ew[i][0] = ew[i][1]; ew[i][1] = ew[i][2]; }
            ew[0][2] = e0; ew[1][2] = e1; ew[2][2] = e;
            // stage C: centre (r-2, c-2)
            if (r >= 2 && c >= 2) {
                bit_t o = 0;
                for (int i = 0; i < 3; i++)
                    for (int j = 0; j < 3; j++) o |= ew[i][j];
                out.write(o);
            }
        }
    }
}
