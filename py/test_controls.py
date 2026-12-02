"""Checks for controls_ref.py (Gaussian and DCT controls) against independent computations."""
import io
import sys

import numpy as np
import skimage.data as skd
from PIL import Image
from scipy.fft import dctn

import arith_ref as A
import controls_ref as CR

FAIL = 0


def check(name, cond, info=""):
    global FAIL
    info = str(info.tolist() if isinstance(info, np.ndarray) else info)
    print(("PASS " if cond else "FAIL ") + name + (f"  [{info}]" if info else ""))
    FAIL += 0 if cond else 1


rng = np.random.default_rng(11)
imgs = [skd.camera()[100:260, 50:250], skd.coins()[:120, :144], rng.integers(0, 256, (37, 53)).astype(np.uint8),
        (rng.integers(0, 2, (40, 48)) * 255).astype(np.uint8), np.full((16, 24), 255, np.uint8)]


# ---------------------------------------------------------------- Gaussian
def gauss_independent(img, t):
    """Separable integer correlation with np.convolve (taps symmetric), then the same final rounding."""
    p = img.astype(np.int64)
    H, W = p.shape
    h = np.array([np.convolve(row, t[::-1], mode="valid") for row in p])          # H x (W-4)
    v = np.array([np.convolve(col, t[::-1], mode="valid") for col in h.T]).T     # (H-4) x (W-4)
    out = np.zeros((H, W), np.uint8)
    out[2:-2, 2:-2] = np.clip((v + 32768) >> 16, 0, 255)
    return out


for n in (None, 1, 2):
    t = np.array(CR.gauss_taps(n))
    ok = all(np.array_equal(CR.gaussian(im, csd=n)[0], gauss_independent(im, t)) for im in imgs)
    check(f"Gaussian (CSD {n}) equals an independent np.convolve computation on 5 images", ok, t)
check("exact taps sum to 256 and are symmetric", sum(CR.G_TAPS) == 256 and CR.G_TAPS == CR.G_TAPS[::-1])
g = np.exp(-np.arange(-2, 3) ** 2 / 2); g /= g.sum()
check("round(256 g) for sigma = 1 is (14, 63, 103, 63, 14), sum 257 (why the centre pair was adjusted)",
      tuple(np.round(256 * g).astype(int)) == (14, 63, 103, 63, 14))
cand = [(a, b, 256 - 2 * a - 2 * b) for a in range(10, 18) for b in range(58, 66)]
best = min(cand, key=lambda c: sum((np.array([c[0], c[1], c[2], c[1], c[0]]) - 256 * g) ** 2))
check("(14, 62, 104) minimises the squared tap error among symmetric sum-256 tap sets", best == (14, 62, 104), best)
for n in (1, 2, 3, 4):
    t = CR.gauss_taps(n)
    check(f"CSD {n} taps have <= {n} digits and N >= 3 gives the exact taps", all(A.csd_count(x) <= n for x in t)
          and (t == CR.G_TAPS) == (n >= 3), t)
ok = all(np.array_equal(CR.gaussian(im, mult="mul8u_1JFF")[0], CR.gaussian(im)[0]) and
         np.array_equal(CR.gaussian(im, adder="add16u_1E2")[0], CR.gaussian(im)[0]) for im in imgs)
check("library-exact mul8u_1JFF and add16u_1E2 reproduce the exact Gaussian", ok)
ok = all(np.array_equal(CR.gaussian(im, mode=m, k=0)[0], CR.gaussian(im)[0]) for im in imgs for m in ("trn", "rnd"))
check("k = 0 truncation/rounding is the exact design", ok)
check("flat white image stays 255 for the exact taps (unity DC gain)",
      (CR.gaussian(imgs[-1])[0][CR.VALID_G] == 255).all())
info = CR.gaussian(imgs[-1], csd=1)[1]
check("CSD 1 taps (sum 288) clip on a white image", info["clipped"] > 0, info)

# ---------------------------------------------------------------- DCT
C = CR.dct_float_matrix()
check("float DCT matrix is orthonormal", np.allclose(C @ C.T, np.eye(8)))
check("D_EXACT entries lie in [-126, 126] (signed 8-bit)", np.abs(CR.D_EXACT).max() == 126)
for im in imgs[:4]:
    H, W = (im.shape[0] // 8) * 8, (im.shape[1] // 8) * 8
    Zf = dctn(CR.blocks(im).astype(float), axes=(1, 2), norm="ortho")
    Z = CR.dct8(im)[0]
    d = np.abs(Z - Zf).max()
    rel = np.abs(Z - Zf).max() / max(np.abs(Zf).max(), 1)
    check(f"integer DCT close to scipy dctn(norm='ortho') on a {im.shape} image (|diff| <= 2% of max |Z| + 4)",
          d <= 0.02 * np.abs(Zf).max() + 4, f"max |diff| {d:.2f}, {100 * rel:.2f}% of max |Z|")
Xb = CR.blocks(imgs[0])
Y = np.einsum("nrx,ux->nru", Xb, CR.D_EXACT)
Zi = (np.einsum("vr,nru->nvu", CR.D_EXACT, (Y + 128) >> 8) + 128) >> 8
check("dct8 equals an independent einsum of the same datapath", np.array_equal(Zi, CR.dct8(imgs[0])[0]))
ok = all(np.array_equal(CR.dct8(im, mult="mul8s_1KV8")[0], CR.dct8(im)[0]) for im in imgs[:4])
check("library-exact mul8s_1KV8 reproduces the exact DCT", ok)
for n in (1, 2, 3):
    D = CR.dct_matrix(n)
    check(f"CSD {n} matrix entries have <= {n} digits", all(A.csd_count(int(x)) <= n for x in D.ravel()),
          f"{int((D != CR.D_EXACT).sum())} of 64 entries changed")
nd = max(A.csd_count(int(x)) for x in CR.D_EXACT.ravel())
check("CSD with the max digit count of D_EXACT reproduces it", np.array_equal(CR.dct_matrix(nd), CR.D_EXACT), nd)
blk = np.zeros((8, 16), np.uint8) + 128
blk[:, 8:] = 228
Zb = CR.dct8(blk)[0]
dc = ((91 * 8 * ((91 * 8 * 100 + 128) >> 8)) + 128) >> 8     # D_EXACT[0, :] = 91 = round(256 / sqrt(8))
check("flat blocks: only DC nonzero; DC = the Q8 datapath value (808 for mean 228; float DCT gives 800)",
      (Zb[:, 1:, :] == 0).all() and (Zb[:, 0, 1:] == 0).all() and Zb[0, 0, 0] == 0 and Zb[1, 0, 0] == dc == 808,
      Zb[:, 0, 0])

# ---------------------------------------------------------------- JPEG pieces
check("qtable(50) is the standard luminance table", np.array_equal(CR.qtable(50), CR.STD_LUMA))
ZZ = np.array([0, 1, 8, 16, 9, 2, 3, 10, 17, 24, 32, 25, 18, 11, 4, 5, 12, 19, 26, 33, 40, 48, 41, 34, 27, 20, 13, 6,
               7, 14, 21, 28, 35, 42, 49, 56, 57, 50, 43, 36, 29, 22, 15, 23, 30, 37, 44, 51, 58, 59, 52, 45, 38, 31,
               39, 46, 53, 60, 61, 54, 47, 55, 62, 63])
for Q in (10, 25, 50, 75, 90, 95):
    buf = io.BytesIO()
    Image.fromarray(imgs[0]).save(buf, "JPEG", quality=Q)
    q = np.array(Image.open(io.BytesIO(buf.getvalue())).quantization[0])
    nat = np.zeros(64, int)
    nat[ZZ] = q
    ours = CR.qtable(Q).ravel()
    check(f"qtable({Q}) equals Pillow/libjpeg's luminance table", np.array_equal(ours, q) or np.array_equal(ours, nat),
          "natural order" if np.array_equal(ours, q) else ("zigzag order" if np.array_equal(ours, nat) else "no match"))
Zq = np.array([-15, -8, -7, 0, 7, 8, 15, 24])
check("quantise rounds half away from zero", np.array_equal(CR.quantise(Zq, np.int64(16)), [-1, -1, 0, 0, 0, 1, 1, 2]))
check("entropy of a constant is 0", CR.entropy_bpp(np.zeros((50, 8, 8), np.int64)) == 0.0)
u = np.zeros((64, 8, 8), np.int64)
u[:, 0, 0] = np.repeat(np.arange(4), 16)
check("entropy: DC uniform over 4 values, rest constant = 2/64 bpp", abs(CR.entropy_bpp(u) - 2 / 64) < 1e-12)
im = imgs[0]
H, W = (im.shape[0] // 8) * 8, (im.shape[1] // 8) * 8
rec = CR.reconstruct(CR.quantise(CR.dct8(im)[0], np.ones((8, 8), np.int64)), np.ones((8, 8), np.int64), H, W)
ps = 10 * np.log10(255 ** 2 / np.mean((rec.astype(float) - im[:H, :W]) ** 2))
check("integer DCT + float IDCT without quantisation reconstructs above 45 dB", ps > 45, f"{ps:.2f} dB")
r1 = np.array([0.3, 0.5, 0.8, 1.2, 1.8, 2.6])
p1 = np.array([28.0, 31.0, 34.0, 37.0, 40.0, 43.0])
check("BD-rate of the same curve with 10% fewer bits = -10%", abs(CR.bd_rate(r1, p1, 0.9 * r1, p1) + 10) < 1e-9)
check("BD-PSNR of the same curve +0.5 dB = +0.5", abs(CR.bd_psnr(r1, p1, r1, p1 + 0.5) - 0.5) < 1e-9)
check("BD-rate is +inf (undefined) when the PSNR ranges overlap by less than half",
      CR.bd_rate(r1, p1, r1, p1 - 9.0) == float("inf") and np.isfinite(CR.bd_rate(r1, p1, r1, p1 - 6.0)))
print("\nTOTAL FAILURES:", FAIL)
sys.exit(1 if FAIL else 0)
