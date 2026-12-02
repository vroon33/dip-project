// C/RTL testbench: compares the DCT coefficients with golden vectors from py/controls_ref.py.
// Vectors: <set>_in.dat = pixels in (block, r, x) order; <set>_out.dat = coefficients in
// (block, u, v) order (one output word per block column u); <set>_meta.txt = "nblocks".
#include <cstdio>
#include <vector>

#include "dct.h"
#include "tb_vectors.h"

static bool read_dat(const char *path, std::vector<long long> &v, size_t n) {
    FILE *f = fopen(path, "r");
    if (!f) { printf("cannot open %s\n", path); return false; }
    v.resize(n);
    for (size_t i = 0; i < n; i++)
        if (fscanf(f, "%lld", &v[i]) != 1) { printf("short file %s\n", path); fclose(f); return false; }
    fclose(f);
    return true;
}

int main() {
    int fails = 0;
    for (int s = 0; s < N_VEC; s++) {
        char path[1024];
        int nb;
        snprintf(path, sizeof path, "%s/%s_meta.txt", VEC_DIR, VEC_NAMES[s]);
        FILE *f = fopen(path, "r");
        if (!f || fscanf(f, "%d", &nb) != 1) { printf("bad meta %s\n", path); return 1; }
        fclose(f);
        size_t n = (size_t)nb * 64;
        std::vector<long long> pin, gout;
        snprintf(path, sizeof path, "%s/%s_in.dat", VEC_DIR, VEC_NAMES[s]);
        if (!read_dat(path, pin, n)) return 1;
        snprintf(path, sizeof path, "%s/%s_out.dat", VEC_DIR, VEC_NAMES[s]);
        if (!read_dat(path, gout, n)) return 1;
        hls::stream<row_t> in;
        hls::stream<col_t> out;
        for (size_t w = 0; w < n / 8; w++) {
            row_t word = 0;
            for (int x = 0; x < 8; x++) word.range(8 * x + 7, 8 * x) = (unsigned)pin[8 * w + x];
            in.write(word);
        }
        dct_hls(in, out, (ap_uint<16>)nb);
        long bad = 0;
        for (size_t w = 0; w < n / 8; w++) {
            col_t word = out.read();
            for (int v = 0; v < 8; v++) {
                ap_int<16> z;
                z.range(15, 0) = word.range(16 * v + 15, 16 * v);
                if (z.to_int() != gout[8 * w + v]) {
                    if (bad < 5) printf("  mismatch %s at %zu: %d/%lld\n", VEC_NAMES[s], 8 * w + v, z.to_int(), gout[8 * w + v]);
                    bad++;
                }
            }
        }
        if (!in.empty() || !out.empty()) { printf("  %s: streams not drained\n", VEC_NAMES[s]); bad++; }
        printf("%-24s %5d blocks: %s (%ld mismatches)\n", VEC_NAMES[s], nb, bad ? "FAIL" : "PASS", bad);
        fails += bad ? 1 : 0;
    }
    printf("%s: %d of %d sets failed\n", CONFIG_NAME, fails, N_VEC);
    return fails ? 1 : 0;
}
