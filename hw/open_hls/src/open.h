// Binarise (p > t on rows/cols 2..H-3, 0 on the border) and 3x3 binary opening (erosion then
// dilation, pixels outside the image count as 0). Integer semantics of py/seg_ref.py
// opening(binarise(.)) (PROPOSAL, not agreed with the team). Exact only: no approximation axis.
#ifndef OPEN_H
#define OPEN_H

#include <ap_int.h>
#include <hls_stream.h>

const int MAX_W = 1024;
const int MAX_H = 1024;

typedef ap_uint<8> pix_t;
typedef ap_uint<1> bit_t;

void open_hls(hls::stream<pix_t> &in, hls::stream<bit_t> &out, ap_uint<11> rows, ap_uint<11> cols, ap_int<10> t);

#endif
