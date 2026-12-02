// Otsu threshold (decision-valued), integer datapath of py/seg_ref.py otsu_threshold() (PROPOSAL,
// not agreed with the team). Input: npix pixel values (the valid region of the Gaussian output).
// Output: threshold t in 8-bit units (foreground p > t), or -1 when no threshold has two nonempty
// classes.
#ifndef OTSU_H
#define OTSU_H

#include <ap_int.h>
#include <hls_stream.h>

#include "otsu_cfg.h"  // generated per design point: BITS (histogram bits), KSH (word-length reduction)

#if !defined(BITS) || !defined(KSH)
#error "otsu_cfg.h must define BITS and KSH"
#endif
#if BITS < 1 || BITS > 8 || KSH < 0 || KSH > 17
#error "parameter out of range"
#endif

const int MAX_NPIX = (1 << 18) - 1;   // N < 2^18 (BSDS valid region: 477 x 317 = 151,209)

typedef ap_uint<8> pix_t;
typedef ap_int<10> thr_t;

void otsu_hls(hls::stream<pix_t> &in, ap_uint<18> npix, thr_t &thr);

#endif
