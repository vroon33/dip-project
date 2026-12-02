// Otsu: phase 1 builds a 2^BITS-bin histogram of p >> (8 - BITS); phase 2 walks t = 0 .. L-2 with
// w(t), m(t) accumulated on the fly and keeps the first t maximising n^2 / d through the
// division-free compare  nk_t^2 * dk_b > nk_b^2 * dk_t,  nk = |n| >> KSH, dk = d >> 2 KSH,
// n = N m - mT w, d = w (N - w). Thresholds with d = 0 or dk = 0 are skipped (py/seg_ref.py).
#include "otsu.h"

#ifndef __SYNTHESIS__
#include <cassert>
#endif

const int L = 1 << BITS;
const int MW = 18 + BITS;          // m(t), mT < 2^18 * 2^BITS
const int NW = 18 + MW;            // |n| < N * mT < 2^(36 + BITS)
const int NKW = NW - KSH;          // |n| >> KSH
const int DW = 36;                 // d < 2^36
const int DKW = DW - 2 * KSH;      // d >> 2 KSH (>= 2 bits for KSH <= 17)
const int PW = 2 * NKW + DKW;      // compare products

void otsu_hls(hls::stream<pix_t> &in, ap_uint<18> npix, thr_t &thr) {
#ifndef __SYNTHESIS__
    assert(npix <= MAX_NPIX);
#endif
    // Two histogram banks (even / odd pixel index): each bank is read-modified-written every second
    // iteration, so the RAM read-add-write has two cycles while the stream takes one pixel per clock
    // (a single bank needed 9.4 ns for the read-add-write, csynth of 2026-11-06). Bin counts are the
    // sums of the two banks.
    ap_uint<18> hist0[L], hist1[L];
init:
    for (int i = 0; i < L; i++) {
#pragma HLS PIPELINE II = 1
        hist0[i] = 0;
        hist1[i] = 0;
    }
    ap_uint<MW> mT = 0;
acc:
    for (ap_uint<19> i = 0; i < npix; i++) {
#pragma HLS PIPELINE II = 1
#pragma HLS LOOP_TRIPCOUNT min = 1 max = 262143
#pragma HLS DEPENDENCE variable = hist0 type = inter direction = RAW distance = 2 dependent = true
#pragma HLS DEPENDENCE variable = hist1 type = inter direction = RAW distance = 2 dependent = true
        ap_uint<BITS> v = in.read() >> (8 - BITS);
        if (i[0] == 0)
            hist0[v] = hist0[v] + 1;
        else
            hist1[v] = hist1[v] + 1;
        mT += v;
    }
    const ap_uint<18> N = npix;
    ap_uint<18> w = 0;
    ap_uint<MW> m = 0;
    int best = -1;
    ap_uint<2 * NKW> bn2 = 0;
    ap_uint<DKW> bd = 1;
    // The scan is not pipelined: its compare carries the best (n^2, d) from one threshold to the next
    // through products of up to 124 bits, which cannot close in one 10 ns cycle (forcing II = 1 gave
    // 16.6-17.8 ns post-route). It runs 2^BITS - 1 iterations, against npix for the histogram.
scan:
    for (int t = 0; t < L - 1; t++) {
#pragma HLS PIPELINE off
        ap_uint<18> h = hist0[t] + hist1[t];
        w += h;
        m += (ap_uint<MW>)h * t;
        ap_uint<DW> d = (ap_uint<DW>)w * (ap_uint<18>)(N - w);
        if (d == 0) continue;
        ap_int<NW + 1> n = (ap_int<NW + 1>)((ap_uint<NW>)N * m) - (ap_int<NW + 1>)((ap_uint<NW>)mT * w);
        ap_uint<NW> an = n < 0 ? (ap_uint<NW>)(-n) : (ap_uint<NW>)n;
        ap_uint<NKW> nk = an >> KSH;
        ap_uint<DKW> dk = d >> (2 * KSH);
        if (dk == 0) continue;
        ap_uint<2 * NKW> n2 = (ap_uint<2 * NKW>)nk * nk;
        ap_uint<PW> lhs = (ap_uint<PW>)n2 * bd, rhs = (ap_uint<PW>)bn2 * dk;
        if (best < 0 || lhs > rhs) {
            best = t;
            bn2 = n2;
            bd = dk;
        }
    }
    thr = best < 0 ? (thr_t)-1 : (thr_t)((best + 1) * (1 << (8 - BITS)) - 1);
}
