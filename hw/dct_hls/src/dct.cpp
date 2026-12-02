// 8x8 DCT, row-column: per block, a row pass (one block row per clock, 64 products with constant
// coefficients, slot m8s) and a column pass (one block column per clock, 64 constant products).
//   X = p - 128; Y[r][u] = sum_x D[u][x] X[r][x]; y = Q(Y, 8 + QK) >> 8 (Q = trn or rnd)
//   Z[v][u] = sum_r D[v][r] y[r][u]; out = (Z + 128) >> 8
// Same arithmetic as py/controls_ref.py dct8(); D is a compile-time constant (dct_cfg.h).
#include "dct.h"

#include "slots_cfg.h"   // generated: may define M8S_FN as an EvoApproxLib C model

static const ap_int<9> D[8][8] = DCT_D;   // |D| <= 128

typedef ap_int<8> x_t;       // level-shifted pixel
typedef ap_int<17> prod_t;   // 8 x 9 bits
typedef ap_int<21> Y_t;      // |Y| <= 8 * 128 * 128
typedef ap_int<14> y_t;      // |y| <= 4097
typedef ap_int<26> Z_t;      // |Z| <= 8 * 128 * 4097

static ap_int<16> mul_m8s(x_t a, ap_int<9> b) {
#ifdef M8S_FN
    // low byte of each input in, low 16 bits out, as py/eal.py (slot m8s; |b| <= 126 here)
    ap_uint<16> raw = (ap_uint<16>)((uint16_t)M8S_FN((uint8_t)(a.to_int() & 0xFF), (uint8_t)(b.to_int() & 0xFF)));
    ap_int<16> r;
    r.range(15, 0) = raw;
    return r;
#else
    return (ap_int<16>)((prod_t)a * b);
#endif
}

static y_t quant(Y_t Y) {
#if QMODE == 1
    return (y_t)((Y >> (8 + QK)) << QK);
#else
    ap_int<22> s = (ap_int<22>)Y + (1 << (7 + QK));
    return (y_t)((s >> (8 + QK)) << QK);
#endif
}

void dct_hls(hls::stream<row_t> &in, hls::stream<col_t> &out, ap_uint<16> nblocks) {
    y_t yb[8][8];
#pragma HLS ARRAY_PARTITION variable = yb complete dim = 0
blocks:
    for (ap_uint<17> b = 0; b < nblocks; b++) {
#pragma HLS LOOP_TRIPCOUNT min = 1 max = 4096
    rows:
        for (int r = 0; r < 8; r++) {
#pragma HLS PIPELINE II = 1
            row_t w = in.read();
            x_t X[8];
            for (int x = 0; x < 8; x++) X[x] = (x_t)((ap_int<10>)w.range(8 * x + 7, 8 * x) - 128);
            for (int u = 0; u < 8; u++) {
                Y_t acc = 0;
                for (int x = 0; x < 8; x++) acc += mul_m8s(X[x], D[u][x]);
                yb[r][u] = quant(acc);
            }
        }
    cols:
        for (int u = 0; u < 8; u++) {
#pragma HLS PIPELINE II = 1
            col_t w = 0;
            for (int v = 0; v < 8; v++) {
                Z_t acc = 0;
                for (int r = 0; r < 8; r++) acc += (Z_t)D[v][r] * yb[r][u];
                ap_int<16> z = (ap_int<16>)((acc + 128) >> 8);
                w.range(16 * v + 15, 16 * v) = z.range(15, 0);
            }
            out.write(w);
        }
    }
}
