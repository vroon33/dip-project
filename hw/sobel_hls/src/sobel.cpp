// Streaming 3x3 Sobel with a 2-row line buffer, one pixel per clock (II = 1).
//
// Input : rows x cols pixels in raster order on `in`.
// Output: rows x cols values of M and E in raster order; the 1-pixel border is 0.
// Output (orow, ocol) is produced when input (orow+1, ocol+1) arrives, so the loop runs
// (rows+1) x (cols+1) iterations; the extra row/column only flush border outputs.
//
// Datapath decomposition (adder slots of the spec, section 6):
//   Gx = [(p3 + p9) + 2*p6] + ( -[(p1 + p7) + 2*p4] )
//   Gy = [(p7 + p9) + 2*p8] + ( -[(p1 + p3) + 2*p2] )
//          u8        u12     s12      u8        u12
//   M  = |q(Gx)| + |q(Gy)|  (u12), then q(M)
// The adders use the EvoApproxLib widths (8u -> 9 bits, 12u -> 13 bits, 12se -> 13 bits signed)
// so approximate models can replace them later. Here they are exact.
#include "sobel.h"

#ifndef __SYNTHESIS__
#include <cassert>
#endif

// Adder slots. adders_cfg.h (generated per build) may define U8_FN, U12G_FN, U12M_FN, S12_FN as
// EvoApproxLib C models (and #include their .c files). Undefined slots use exact '+'.
// Encodings (verified): add8u 9-bit out; add12u 13-bit out; add12se 12-bit two's complement in,
// 13-bit two's complement out. Every model is called as f(first operand, second operand).
// Bounds (py/test_eal.py, all 78 circuits): no slot input ever exceeds its width, so the
// casts below never change a value.
#include "adders_cfg.h"

static ap_uint<9> add_u8(ap_uint<8> a, ap_uint<8> b) {
#ifdef U8_FN
    return (ap_uint<9>)(U8_FN(a.to_uint64(), b.to_uint64()) & 0x1FF);
#else
    return (ap_uint<9>)a + b;
#endif
}
static ap_uint<13> add_u12g(ap_uint<12> a, ap_uint<12> b) {
#ifdef U12G_FN
    return (ap_uint<13>)(U12G_FN(a.to_uint64(), b.to_uint64()) & 0x1FFF);
#else
    return (ap_uint<13>)a + b;
#endif
}
static ap_uint<13> add_u12m(ap_uint<12> a, ap_uint<12> b) {
#ifdef U12M_FN
    return (ap_uint<13>)(U12M_FN(a.to_uint64(), b.to_uint64()) & 0x1FFF);
#else
    return (ap_uint<13>)a + b;
#endif
}
static ap_int<13> add_s12(ap_int<12> a, ap_int<12> b) {
#ifdef S12_FN
    ap_uint<13> raw = S12_FN((uint64_t)a.to_int64() & 0xFFF, (uint64_t)b.to_int64() & 0xFFF) & 0x1FFF;
    ap_int<13> r;
    r.range(12, 0) = raw;  // reinterpret the 13 bits as two's complement
    return r;
#else
    return (ap_int<13>)a + b;
#endif
}

// Quantise Gx/Gy (signed). Truncate: (x >> k) << k, a floor shift on ap_int.
static ap_int<13> q_g(ap_int<13> x) {
#if Q_POINT == 2 && Q_K > 0
#if Q_MODE == 0
    return (x >> Q_K) << Q_K;
#else
    ap_int<14> t = (ap_int<14>)x + (1 << (Q_K - 1));
    return (ap_int<13>)((t >> Q_K) << Q_K);
#endif
#else
    return x;
#endif
}

// Quantise M (unsigned).
static ap_uint<13> q_m(ap_uint<13> x) {
#if Q_POINT == 1 && Q_K > 0
#if Q_MODE == 0
    return (x >> Q_K) << Q_K;
#else
    ap_uint<14> t = (ap_uint<14>)x + (1 << (Q_K - 1));
    return (ap_uint<13>)((t >> Q_K) << Q_K);
#endif
#else
    return x;
#endif
}

static ap_uint<12> abs13(ap_int<13> x) {
    return (x < 0) ? (ap_uint<12>)(-x) : (ap_uint<12>)x;
}

static mag_t sobel_mag(pix_t p1, pix_t p2, pix_t p3, pix_t p4, pix_t p6, pix_t p7, pix_t p8,
                       pix_t p9) {
    ap_uint<9> lx = add_u8(p1, p7), rx = add_u8(p3, p9);
    ap_uint<9> ty = add_u8(p1, p3), by = add_u8(p7, p9);
    ap_uint<13> lx2 = add_u12g(lx, (ap_uint<12>)p4 << 1);
    ap_uint<13> rx2 = add_u12g(rx, (ap_uint<12>)p6 << 1);
    ap_uint<13> ty2 = add_u12g(ty, (ap_uint<12>)p2 << 1);
    ap_uint<13> by2 = add_u12g(by, (ap_uint<12>)p8 << 1);
    // these sums are <= 1023 for every circuit (exact: 1020), so they and their negations
    // fit ap_int<12> (max 2047)
    ap_int<12> nlx2 = -(ap_int<13>)lx2, nty2 = -(ap_int<13>)ty2;
    ap_int<13> gx = add_s12((ap_int<12>)rx2, nlx2);
    ap_int<13> gy = add_s12((ap_int<12>)by2, nty2);
    ap_uint<13> m = add_u12m(abs13(q_g(gx)), abs13(q_g(gy)));
    return q_m(m);
}

void sobel_hls(hls::stream<pix_t> &in, hls::stream<mag_t> &mag_out,
               hls::stream<edge_t> &edge_out, ap_uint<11> rows, ap_uint<11> cols,
               ap_uint<12> T) {
#ifndef __SYNTHESIS__
    // Line buffers hold MAX_W pixels; larger widths would overrun them.
    assert(rows >= 1 && rows <= MAX_H && cols >= 1 && cols <= MAX_W);
#endif
    static pix_t lb0[MAX_W];  // row r-2
    static pix_t lb1[MAX_W];  // row r-1
    pix_t w00 = 0, w01 = 0, w02 = 0, w10 = 0, w11 = 0, w12 = 0, w20 = 0, w21 = 0, w22 = 0;
    ap_uint<11> r = 0, c = 0;
    const ap_uint<22> total = (ap_uint<22>)(rows + 1) * (ap_uint<22>)(cols + 1);

sobel_loop:
    for (ap_uint<22> i = 0; i < total; i++) {
#pragma HLS PIPELINE II = 1
#pragma HLS LOOP_TRIPCOUNT min = 16 max = 1050625
        const bool in_r = (r < rows), in_c = (c < cols);
        pix_t px = 0;
        if (in_r && in_c) px = in.read();
        if (in_c) {
            pix_t top = lb0[c], mid = lb1[c];
            if (in_r) {
                lb0[c] = mid;
                lb1[c] = px;
            }
            w00 = w01; w01 = w02; w02 = top;
            w10 = w11; w11 = w12; w12 = mid;
            w20 = w21; w21 = w22; w22 = px;
        }
        if (r >= 1 && c >= 1) {
            const ap_uint<11> orow = r - 1, ocol = c - 1;
            const bool interior = (orow >= 1) && (orow + 2 <= rows) && (ocol >= 1) &&
                                  (ocol + 2 <= cols);
            mag_t m = 0;
            edge_t e = 0;
            if (interior) {
                // window: w[row][col], rows r-2..r (top..bottom), cols c-2..c (left..right)
                m = sobel_mag(w00, w01, w02, w10, w12, w20, w21, w22);
                e = (m >= T) ? 1 : 0;
            }
            mag_out.write(m);
            edge_out.write(e);
        }
        if (c == cols) {
            c = 0;
            r++;
        } else {
            c++;
        }
    }
}
