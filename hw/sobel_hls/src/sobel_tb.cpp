// Self-checking testbench: runs every golden-vector set listed in tb_vectors.h and compares
// M and E bit for bit. Returns 0 only if every set matches exactly.
#include <cstdio>
#include <vector>

#include "sobel.h"
#include "tb_vectors.h"  // generated: VEC_DIR, VEC_NAMES[], N_VEC

static bool read_dat(const char *path, std::vector<long> &v, size_t n) {
    FILE *fp = fopen(path, "r");
    if (!fp) { printf("ERROR cannot open %s\n", path); return false; }
    v.resize(n);
    for (size_t i = 0; i < n; i++)
        if (fscanf(fp, "%ld", &v[i]) != 1) { printf("ERROR short file %s at %zu\n", path, i); fclose(fp); return false; }
    long extra;
    bool ok = fscanf(fp, "%ld", &extra) != 1;
    if (!ok) printf("ERROR %s has more than %zu values\n", path, n);
    fclose(fp);
    return ok;
}

int main() {
    int failed_sets = 0;
    for (int s = 0; s < N_VEC; s++) {
        char path[1024];
        long rows, cols, T;
        snprintf(path, sizeof path, "%s/%s_meta.txt", VEC_DIR, VEC_NAMES[s]);
        FILE *fp = fopen(path, "r");
        if (!fp || fscanf(fp, "%ld %ld %ld", &rows, &cols, &T) != 3) {
            printf("ERROR bad meta %s\n", path); return 1;
        }
        fclose(fp);
        size_t n = (size_t)rows * cols;
        std::vector<long> pin, gmag, gedge;
        snprintf(path, sizeof path, "%s/%s_in.dat", VEC_DIR, VEC_NAMES[s]);
        if (!read_dat(path, pin, n)) return 1;
        snprintf(path, sizeof path, "%s/%s_mag.dat", VEC_DIR, VEC_NAMES[s]);
        if (!read_dat(path, gmag, n)) return 1;
        snprintf(path, sizeof path, "%s/%s_edge.dat", VEC_DIR, VEC_NAMES[s]);
        if (!read_dat(path, gedge, n)) return 1;

        hls::stream<pix_t> in("in");
        hls::stream<mag_t> mag("mag");
        hls::stream<edge_t> edge("edge");
        for (size_t i = 0; i < n; i++) in.write((pix_t)pin[i]);
        sobel_hls(in, mag, edge, (ap_uint<11>)rows, (ap_uint<11>)cols, (ap_uint<12>)T);

        long mism = 0;
        for (size_t i = 0; i < n; i++) {
            if (mag.empty() || edge.empty()) { printf("ERROR %s: output short at %zu\n", VEC_NAMES[s], i); mism++; break; }
            long m = (long)mag.read(), e = (long)edge.read();
            if (m != gmag[i] || e != gedge[i]) {
                if (mism < 5) printf("  MISMATCH %s r=%zu c=%zu: M hw=%ld py=%ld, E hw=%ld py=%ld\n",
                                     VEC_NAMES[s], i / cols, i % cols, m, gmag[i], e, gedge[i]);
                mism++;
            }
        }
        if (!in.empty() || !mag.empty() || !edge.empty()) { printf("ERROR %s: leftover stream data\n", VEC_NAMES[s]); mism++; }
        printf("%-24s %4ld x %-4ld T=%-4ld : %s (%ld mismatches)\n", VEC_NAMES[s], rows, cols, T,
               mism ? "FAIL" : "PASS", mism);
        if (mism) failed_sets++;
    }
    printf("CONFIG %s: %s (%d of %d sets failed)\n", CONFIG_NAME, failed_sets ? "TEST FAILED" : "TEST PASSED",
           failed_sets, N_VEC);
    return failed_sets ? 1 : 0;
}
