"""Rank agreement and significance for the Harris sweep (harris_sweep.py outputs).
Usage: python harris_rank.py <out prefix of harris_sweep.py>
- Kendall tau-b between PSNR of R (pooled) and (a) mean repeatability, (b) corner fidelity
  (recall of the exact design's corners), over the approximate configs.
- Per config: two-sided sign test of repeatability against exact over the 40 image pairs
  (ties dropped). Pairs within a sequence are not independent, so p-values are indicative only.
"""
import sys
import pandas as pd
from scipy.stats import binomtest, kendalltau

S = pd.read_csv(f"{sys.argv[1]}_summary.csv", index_col=0)
A = S.drop(index="exact")
for b in ("rep_mean", "fid_recall"):
    t, p = kendalltau(A.psnr_R_pooled, A[b])
    print(f"Kendall tau-b(PSNR_R, {b}) over {len(A)} configs: {t:+.3f} (p = {p:.2g})")
t, p = kendalltau(A.fid_recall, A.rep_mean)
print(f"Kendall tau-b(fid_recall, rep_mean): {t:+.3f} (p = {p:.2g})")
A = A.assign(sign_p=[binomtest(int(w), int(w + l), 0.5).pvalue if w + l else 1.0
                     for w, l in zip(A.rep_wins, A.rep_losses)])
pd.set_option("display.width", 200)
print(A.sort_values("psnr_R_pooled", ascending=False)[["psnr_R_pooled", "fid_recall", "rep_mean", "rep_minus_exact",
                                                     "rep_wins", "rep_losses", "sign_p"]].round(4).to_string())
