// C/RTL testbench: compares the Gaussian output with golden vectors from py/controls_ref.py.
#include <cstdio>
#include <vector>

#include "gauss.h"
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
        int rows, cols;
        snprintf(path, sizeof path, "%s/%s_meta.txt", VEC_DIR, VEC_NAMES[s]);
        FILE *f = fopen(path, "r");
        if (!f || fscanf(f, "%d %d", &rows, &cols) != 2) { printf("bad meta %s\n", path); return 1; }
        fclose(f);
        size_t n = (size_t)rows * cols;
        std::vector<long long> pin, gout;
        snprintf(path, sizeof path, "%s/%s_in.dat", VEC_DIR, VEC_NAMES[s]);
        if (!read_dat(path, pin, n)) return 1;
        snprintf(path, sizeof path, "%s/%s_out.dat", VEC_DIR, VEC_NAMES[s]);
        if (!read_dat(path, gout, n)) return 1;
        hls::stream<pix_t> in, out;
        for (size_t i = 0; i < n; i++) in.write((pix_t)pin[i]);
        gauss_hls(in, out, (ap_uint<11>)rows, (ap_uint<11>)cols);
        long bad = 0;
        for (size_t i = 0; i < n; i++) {
            int v = out.read().to_int();
            if (v != gout[i]) {
                if (bad < 5) printf("  mismatch %s at %zu: %d/%lld\n", VEC_NAMES[s], i, v, gout[i]);
                bad++;
            }
        }
        if (!in.empty() || !out.empty()) { printf("  %s: streams not drained\n", VEC_NAMES[s]); bad++; }
        printf("%-24s %4d x %-4d: %s (%ld mismatches)\n", VEC_NAMES[s], rows, cols, bad ? "FAIL" : "PASS", bad);
        fails += bad ? 1 : 0;
    }
    printf("%s: %d of %d sets failed\n", CONFIG_NAME, fails, N_VEC);
    return fails ? 1 : 0;
}
