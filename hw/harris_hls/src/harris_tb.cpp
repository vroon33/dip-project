// C/RTL testbench: compares R and the NMS flag with golden vectors from py/harris_ref.py.
#include <cstdio>
#include <vector>

#include "harris.h"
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
        std::vector<long long> pin, gr, gf;
        snprintf(path, sizeof path, "%s/%s_in.dat", VEC_DIR, VEC_NAMES[s]);
        if (!read_dat(path, pin, n)) return 1;
        snprintf(path, sizeof path, "%s/%s_R.dat", VEC_DIR, VEC_NAMES[s]);
        if (!read_dat(path, gr, n)) return 1;
        snprintf(path, sizeof path, "%s/%s_flag.dat", VEC_DIR, VEC_NAMES[s]);
        if (!read_dat(path, gf, n)) return 1;
        hls::stream<pix_t> in;
        hls::stream<r_t> rs;
        hls::stream<flag_t> fs;
        for (size_t i = 0; i < n; i++) in.write((pix_t)pin[i]);
        harris_hls(in, rs, fs, (ap_uint<11>)rows, (ap_uint<11>)cols);
        long bad = 0, nflag = 0;
        for (size_t i = 0; i < n; i++) {
            long long rv = rs.read().to_int64();
            int fv = fs.read().to_int();
            nflag += fv;
            if (rv != gr[i] || fv != gf[i]) {
                if (bad < 5) printf("  mismatch %s at %zu: R %lld/%lld flag %d/%lld\n", VEC_NAMES[s], i, rv, gr[i], fv, gf[i]);
                bad++;
            }
        }
        if (!in.empty() || !rs.empty() || !fs.empty()) { printf("  %s: streams not drained\n", VEC_NAMES[s]); bad++; }
        printf("%-24s %4d x %-4d: %s (%ld mismatches, %ld corners)\n", VEC_NAMES[s], rows, cols,
               bad ? "FAIL" : "PASS", bad, nflag);
        fails += bad ? 1 : 0;
    }
    printf("%s: %d of %d sets failed\n", CONFIG_NAME, fails, N_VEC);
    return fails ? 1 : 0;
}
