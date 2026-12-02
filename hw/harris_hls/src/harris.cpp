// Streaming Harris: three cascaded 3x3 stages in one pipelined loop (II = 1).
//   stage 0: pixel window   -> Gx, Gy at (r-1, c-1) -> shift -> products A, B, C (slot m11)
//   stage 1: product window -> Sxx, Syy, Sxy at (r-2, c-2) -> R
//   stage 2: R window       -> NMS flag at (r-3, c-3); output R and flag for that pixel
// The loop runs (rows+3) x (cols+3) iterations; stage s sees its input at (r-s, c-s).
// Values outside the valid regions are 0, as in py/harris_ref.py:
//   gradients rows/cols 1..H-2, R rows/cols 2..H-3, flags rows/cols 3..H-4.
#include "harris.h"

#ifndef __SYNTHESIS__
#include <cassert>
#endif

// Adder slots u8, u12g, s12 (as in the Sobel kernel) and the multiplier slot m11.
// adders_cfg.h (generated) may define U8_FN, U12G_FN, S12_FN, M11_FN as EvoApproxLib C models.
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
static ap_int<13> add_s12(ap_int<12> a, ap_int<12> b) {
#ifdef S12_FN
    ap_uint<13> raw = S12_FN((uint64_t)a.to_int64() & 0xFFF, (uint64_t)b.to_int64() & 0xFFF) & 0x1FFF;
    ap_int<13> r;
    r.range(12, 0) = raw;
    return r;
#else
    return (ap_int<13>)a + b;
#endif
}
static ap_uint<22> mul_m11(ap_uint<11> a, ap_uint<11> b) {
#ifdef M11_FN
    return (ap_uint<22>)(M11_FN(a.to_uint64(), b.to_uint64()) & 0x3FFFFF);
#else
    return (ap_uint<22>)a * b;
#endif
}

static void gradients(pix_t p1, pix_t p2, pix_t p3, pix_t p4, pix_t p6, pix_t p7, pix_t p8,
                      pix_t p9, ap_int<13> &gx, ap_int<13> &gy) {
    ap_uint<9> lx = add_u8(p1, p7), rx = add_u8(p3, p9);
    ap_uint<9> ty = add_u8(p1, p3), by = add_u8(p7, p9);
    ap_uint<13> lx2 = add_u12g(lx, (ap_uint<12>)p4 << 1);
    ap_uint<13> rx2 = add_u12g(rx, (ap_uint<12>)p6 << 1);
    ap_uint<13> ty2 = add_u12g(ty, (ap_uint<12>)p2 << 1);
    ap_uint<13> by2 = add_u12g(by, (ap_uint<12>)p8 << 1);
    ap_int<12> nlx2 = -(ap_int<13>)lx2, nty2 = -(ap_int<13>)ty2;
    gx = add_s12((ap_int<12>)rx2, nlx2);
    gy = add_s12((ap_int<12>)by2, nty2);
}

typedef ap_uint<22> prod_t;   // A, B (unsigned products)
typedef ap_int<23> sprod_t;   // C = sign(Ix) sign(Iy) |Ix||Iy|
typedef ap_uint<27> sum_t;    // Sxx, Syy <= 16 * (2^22 - 1)
typedef ap_int<28> ssum_t;    // Sxy

void harris_hls(hls::stream<pix_t> &in, hls::stream<r_t> &r_out, hls::stream<flag_t> &f_out,
                ap_uint<11> rows, ap_uint<11> cols) {
#ifndef __SYNTHESIS__
    assert(rows >= 1 && rows <= MAX_H && cols >= 1 && cols <= MAX_W);
#endif
    // stage 0: pixels
    static pix_t lp0[MAX_W], lp1[MAX_W];
    pix_t p00 = 0, p01 = 0, p02 = 0, p10 = 0, p11 = 0, p12 = 0, p20 = 0, p21 = 0, p22 = 0;
    // stage 1: products
    static prod_t la0[MAX_W], la1[MAX_W], lb0[MAX_W], lb1[MAX_W];
    static sprod_t lc0[MAX_W], lc1[MAX_W];
    prod_t a00 = 0, a01 = 0, a02 = 0, a10 = 0, a11 = 0, a12 = 0, a20 = 0, a21 = 0, a22 = 0;
    prod_t b00 = 0, b01 = 0, b02 = 0, b10 = 0, b11 = 0, b12 = 0, b20 = 0, b21 = 0, b22 = 0;
    sprod_t c00 = 0, c01 = 0, c02 = 0, c10 = 0, c11 = 0, c12 = 0, c20 = 0, c21 = 0, c22 = 0;
    // stage 2: R
    static r_t lr0[MAX_W], lr1[MAX_W];
    r_t r00 = 0, r01 = 0, r02 = 0, r10 = 0, r11 = 0, r12 = 0, r20 = 0, r21 = 0, r22 = 0;

    const ap_int<13> R = rows, C = cols;
    ap_int<13> r = 0, c = 0;
    const ap_uint<22> total = (ap_uint<22>)(rows + 3) * (ap_uint<22>)(cols + 3);

harris_loop:
    for (ap_uint<22> i = 0; i < total; i++) {
#pragma HLS PIPELINE II = 1
#pragma HLS LOOP_TRIPCOUNT min = 16 max = 1054729
        // ---- stage 0: input pixel (r, c), window centre (r-1, c-1)
        {
            const bool in_r = (r < R), in_c = (c < C);
            pix_t px = 0;
            if (in_r && in_c) px = in.read();
            if (in_c) {
                pix_t top = lp0[c], mid = lp1[c];
                if (in_r) { lp0[c] = mid; lp1[c] = px; }
                p00 = p01; p01 = p02; p02 = top;
                p10 = p11; p11 = p12; p12 = mid;
                p20 = p21; p21 = p22; p22 = px;
            }
        }
        // gradient and products at (y1, x1) = (r-1, c-1): stage-1 input
        const ap_int<13> y1 = r - 1, x1 = c - 1;
        prod_t A = 0, B = 0;
        sprod_t Cp = 0;
        if (y1 >= 1 && y1 <= R - 2 && x1 >= 1 && x1 <= C - 2) {
            ap_int<13> gx, gy;
            gradients(p00, p01, p02, p10, p12, p20, p21, p22, gx, gy);
            gx = gx >> SHIFT;  // arithmetic shift (floor)
            gy = gy >> SHIFT;
            ap_uint<11> ax = (gx < 0) ? (ap_uint<11>)(-gx) : (ap_uint<11>)gx;
            ap_uint<11> ay = (gy < 0) ? (ap_uint<11>)(-gy) : (ap_uint<11>)gy;
            A = mul_m11(ax, ax);
            B = mul_m11(ay, ay);
            prod_t P = mul_m11(ax, ay);
            if (gx == 0 || gy == 0) Cp = 0;                       // sign(gx) sign(gy) = 0
            else Cp = ((gx < 0) != (gy < 0)) ? (sprod_t)(-(sprod_t)P) : (sprod_t)P;
        }
        // ---- stage 1: products at (y1, x1), window centre (y1-1, x1-1) = (r-2, c-2)
        {
            const bool in_r = (y1 >= 0 && y1 < R), in_c = (x1 >= 0 && x1 < C);
            if (in_c) {
                prod_t at = la0[x1], am = la1[x1];
                prod_t bt = lb0[x1], bm = lb1[x1];
                sprod_t ct = lc0[x1], cm = lc1[x1];
                if (in_r) {
                    la0[x1] = am; la1[x1] = A;
                    lb0[x1] = bm; lb1[x1] = B;
                    lc0[x1] = cm; lc1[x1] = Cp;
                }
                a00 = a01; a01 = a02; a02 = at; a10 = a11; a11 = a12; a12 = am; a20 = a21; a21 = a22; a22 = A;
                b00 = b01; b01 = b02; b02 = bt; b10 = b11; b11 = b12; b12 = bm; b20 = b21; b21 = b22; b22 = B;
                c00 = c01; c01 = c02; c02 = ct; c10 = c11; c11 = c12; c12 = cm; c20 = c21; c21 = c22; c22 = Cp;
            }
        }
        const ap_int<13> y2 = r - 2, x2 = c - 2;
        r_t Rv = 0;
        if (y2 >= 2 && y2 <= R - 3 && x2 >= 2 && x2 <= C - 3) {
            // binomial [1 2 1]^T [1 2 1]
            sum_t sxx = (sum_t)a00 + 2 * (sum_t)a01 + a02 + 2 * (sum_t)a10 + 4 * (sum_t)a11 + 2 * (sum_t)a12 +
                        a20 + 2 * (sum_t)a21 + a22;
            sum_t syy = (sum_t)b00 + 2 * (sum_t)b01 + b02 + 2 * (sum_t)b10 + 4 * (sum_t)b11 + 2 * (sum_t)b12 +
                        b20 + 2 * (sum_t)b21 + b22;
            ssum_t sxy = (ssum_t)c00 + 2 * (ssum_t)c01 + c02 + 2 * (ssum_t)c10 + 4 * (ssum_t)c11 +
                         2 * (ssum_t)c12 + c20 + 2 * (ssum_t)c21 + c22;
            ap_int<56> det = (ap_int<56>)((ap_uint<54>)sxx * syy) - (ap_int<56>)((ap_int<56>)sxy * sxy);
            ap_uint<28> tr = (ap_uint<28>)sxx + syy;
            ap_uint<56> tr2 = (ap_uint<56>)tr * tr;
            Rv = ((r_t)det << KK) - (r_t)(tr2 * (ap_uint<7>)KN);
        }
        // ---- stage 2: R at (y2, x2), window centre (y2-1, x2-1) = (r-3, c-3)
        {
            const bool in_r = (y2 >= 0 && y2 < R), in_c = (x2 >= 0 && x2 < C);
            if (in_c) {
                r_t rt = lr0[x2], rm = lr1[x2];
                if (in_r) { lr0[x2] = rm; lr1[x2] = Rv; }
                r00 = r01; r01 = r02; r02 = rt;
                r10 = r11; r11 = r12; r12 = rm;
                r20 = r21; r21 = r22; r22 = Rv;
            }
        }
        const ap_int<13> y3 = r - 3, x3 = c - 3;
        if (y3 >= 0 && x3 >= 0) {
            flag_t f = 0;
            if (y3 >= 3 && y3 <= R - 4 && x3 >= 3 && x3 <= C - 4) {
                // strictly greater than the neighbours before it in raster order, >= the ones after
                bool m = (r11 > 0) && (r11 > r00) && (r11 > r01) && (r11 > r02) && (r11 > r10) &&
                         (r11 >= r12) && (r11 >= r20) && (r11 >= r21) && (r11 >= r22);
                f = m ? 1 : 0;
            }
            r_out.write(r11);
            f_out.write(f);
        }
        if (c == C + 2) { c = 0; r++; } else { c++; }
    }
}
