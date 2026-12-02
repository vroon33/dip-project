// C/RTL testbench: compares the Otsu threshold with golden values from py/seg_ref.py.
// Vectors: <set>_in.dat (pixel values, one per line), <set>_meta.txt ("npix"), <set>_thr.dat (t).
#include <cstdio>
#include <vector>

#include "otsu.h"
#include "tb_vectors.h"

int main() {
    int fails = 0;
    for (int s = 0; s < N_VEC; s++) {
        char path[1024];
        int npix, gt;
        snprintf(path, sizeof path, "%s/%s_meta.txt", VEC_DIR, VEC_NAMES[s]);
        FILE *f = fopen(path, "r");
        if (!f || fscanf(f, "%d", &npix) != 1) { printf("bad meta %s\n", path); return 1; }
        fclose(f);
        snprintf(path, sizeof path, "%s/%s_thr.dat", VEC_DIR, VEC_NAMES[s]);
        f = fopen(path, "r");
        if (!f || fscanf(f, "%d", &gt) != 1) { printf("bad golden %s\n", path); return 1; }
        fclose(f);
        snprintf(path, sizeof path, "%s/%s_in.dat", VEC_DIR, VEC_NAMES[s]);
        f = fopen(path, "r");
        if (!f) { printf("cannot open %s\n", path); return 1; }
        hls::stream<pix_t> in;
        for (int i = 0; i < npix; i++) {
            int v;
            if (fscanf(f, "%d", &v) != 1) { printf("short file %s\n", path); fclose(f); return 1; }
            in.write((pix_t)v);
        }
        fclose(f);
        thr_t t;
        otsu_hls(in, (ap_uint<18>)npix, t);
        bool bad = t.to_int() != gt || !in.empty();
        printf("%-24s %7d px: %s (t %d, golden %d)\n", VEC_NAMES[s], npix, bad ? "FAIL" : "PASS", t.to_int(), gt);
        fails += bad ? 1 : 0;
    }
    printf("%s: %d of %d sets failed\n", CONFIG_NAME, fails, N_VEC);
    return fails ? 1 : 0;
}
