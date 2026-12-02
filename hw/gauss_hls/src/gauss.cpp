// Streaming separable 5-tap Gaussian, one pixel per clock (II = 1).
//   horizontal: 5-pixel shift register of the current row; P_i = p[c-4+i] * t_i (slot m8u),
//               h = ((P0 + P4) + (P1 + P3)) + P2 (slot u16); h belongs to pixel (r, c-2)
//   point quantisation of h (trn / rnd, QK bits, scale kept)
//   vertical:   4 line buffers of q; v = sum_j t_j q[r-4+j][c-2]; out(r-2, c-2) =
//               min((v + 2^15) >> 16, 255)
// The loop runs (rows+2) x (cols+2) iterations and writes out(r-2, c-2) for r, c >= 2, i.e. every
// pixel once in raster order. Valid outputs: rows/cols 2..H-3 (as py/controls_ref.py); 0 elsewhere.
#include "gauss.h"

#ifndef __SYNTHESIS__
#include <cassert>
#endif

#include "slots_cfg.h"   // generated: may define M8U_FN and U16_FN as EvoApproxLib C models

typedef ap_uint<16> prod_t;   // pixel x tap (8 x 8 bits)
typedef ap_uint<17> h_t;      // horizontal sum <= 255 * 288 = 73440
typedef ap_uint<25> v_t;      // vertical sum   <= 73440 * 288 < 2^25

static prod_t mul_m8u(ap_uint<8> a, ap_uint<8> b) {
#ifdef M8U_FN
    return (prod_t)(M8U_FN(a.to_uint64(), b.to_uint64()) & 0xFFFF);
#else
    return (prod_t)a * b;
#endif
}
static h_t add_u16(ap_uint<17> a, ap_uint<17> b) {
#ifdef U16_FN
    return (h_t)(U16_FN(a.to_uint64() & 0xFFFF, b.to_uint64() & 0xFFFF) & 0x1FFFF);
#else
    return (h_t)(a + b);
#endif
}

static h_t quant(h_t h) {
#if QMODE == 0 || QK == 0
    return h;
#elif QMODE == 1
    return (h_t)((h >> QK) << QK);
#else
    ap_uint<18> s = (ap_uint<18>)h + (1 << (QK - 1));
    return (h_t)((s >> QK) << QK);
#endif
}

void gauss_hls(hls::stream<pix_t> &in, hls::stream<pix_t> &out, ap_uint<11> rows, ap_uint<11> cols) {
#ifndef __SYNTHESIS__
    assert(rows >= 1 && rows <= MAX_H && cols >= 1 && cols <= MAX_W);
#endif
    static h_t l0[MAX_W], l1[MAX_W], l2[MAX_W], l3[MAX_W];   // q of rows r-4 .. r-1
    pix_t s0 = 0, s1 = 0, s2 = 0, s3 = 0, s4 = 0;            // p[r][c-4 .. c]
    const ap_uint<8> t0 = T0, t1 = T1, t2 = T2;
row:
    for (ap_uint<12> r = 0; r < rows + 2; r++) {
col:
        for (ap_uint<12> c = 0; c < cols + 2; c++) {
#pragma HLS PIPELINE II = 1
#pragma HLS LOOP_TRIPCOUNT min = 1 max = 1026
            bool inside = r < rows && c < cols;
            pix_t p = 0;
            if (inside) p = in.read();
            s0 = s1; s1 = s2; s2 = s3; s3 = s4; s4 = p;
            // horizontal sum for pixel (r, c-2), valid for c-2 in 2..cols-3
            h_t h = add_u16(add_u16(add_u16(mul_m8u(s0, t0), mul_m8u(s4, t0)),
                                    add_u16(mul_m8u(s1, t1), mul_m8u(s3, t1))),
                            mul_m8u(s2, t2));
            h_t q = quant(h);
            pix_t o = 0;
            if (inside && c >= 4) {
                ap_uint<11> cc = c - 2;
                h_t a0 = l0[cc], a1 = l1[cc], a2 = l2[cc], a3 = l3[cc];
                if (r >= 4) {
                    v_t v = (v_t)a0 * t0 + (v_t)a1 * t1 + (v_t)a2 * t2 + (v_t)a3 * t1 + (v_t)q * t0;
                    ap_uint<10> y = (v + (1 << 15)) >> 16;
                    o = y > 255 ? (pix_t)255 : (pix_t)y;
                }
                l0[cc] = a1; l1[cc] = a2; l2[cc] = a3; l3[cc] = q;
            }
            if (r >= 2 && c >= 2) out.write(o);
        }
    }
}
