# Does PSNR Lie?

Task-level evaluation of approximate hardware for classical image-processing operators.
Course project for CS7.404 Digital Image Processing, IIIT Hyderabad, by Balasubramaniam,
Varun Shastry and Mohit Ganne.

Hardware designers usually accept an approximate image operator when its output is close to the
exact one in PSNR. We test that rule on five tasks: Sobel edge detection, Harris corners,
Gaussian denoising, an 8×8 DCT, and a segmentation pipeline (Gaussian, Otsu threshold, opening).
Each task gets many approximate designs, from truncation, rounding, fewer coefficient digits, and
approximate adders and multipliers from EvoApproxLib. Each design is scored with PSNR and with a
task metric, and is built in HLS for an AMD Zynq-7000 FPGA (`xc7z020clg400-1`): 257 designs in
total, all implemented with Vivado.

## Layout

| Path | Content |
| --- | --- |
| `py/` | Bit-exact Python references of every operator and its approximations (`arith_ref.py`, `harris_ref.py`, `controls_ref.py`, `seg_ref.py`), the EvoApproxLib C models through ctypes (`eal.py`), the metrics (`metrics.py`, `harris_eval.py`, `bsds_bench.py`: a Python port of the BSDS500 boundary benchmark), and their tests (`test_*.py`) |
| `exp/` | Sweeps and analyses: task scores of every design, cost against quality, the safe-PSNR table, image dependence (RQ4), error mechanism, figures |
| `hw/` | One HLS kernel per operator (`sobel_hls`, `harris_hls`, `gauss_hls`, `dct_hls`, `otsu_hls`, `open_hls`): source, testbench, golden-vector generator, SLURM scripts, and the post-route results (`postroute.csv`; `postroute_fabric.csv` for the multiplierless builds; `power.csv` from simulated switching activity for Sobel and Harris) |
| `hw/evoapprox_characterize/` | Error statistics of the EvoApproxLib circuits, and the circuit parameter tables that `py/eal.py` reads |
| `ada/` | MATLAB scripts that score the Sobel sweep with the official BSDS500 benchmark |
| `results/` | Result tables and logs (`results/safe_psnr.log` is the safe-PSNR table) |
| `figures/` | Figures, PDF and PNG, from `exp/make_figures.py` |
| `logs/` | `asic_vs_fpga.log` (library area against FPGA LUTs) and `make_figures.log` |

## Requirements

- Python 3.12 with numpy, scipy, OpenCV, scikit-image, pandas and matplotlib.
- `gcc`: `py/eal.py` compiles the EvoApproxLib C models on first use.
- EvoApproxLib: `git clone https://github.com/ehw-fit/evoapproxlib` (we used commit `ec28be8`), then
  set `EVOAPPROXLIB` to the clone, or put it at `../deps/evoapproxlib` next to this repository.
- For `hw/`: AMD Vitis HLS and Vivado 2025.1.
- For `ada/`: MATLAB (we used R2026b) and the official benchmark code from the BSDS500 archive.

## Data (not included)

- BSDS500 (`BSR_bsds500.tgz`, Berkeley). The sweeps use the validation images.
- The Oxford affine covariant regions data set, for Harris.

## Tests

```bash
cd py
python test_arith_ref.py && python test_metrics.py && python test_harris.py && python test_controls.py && python test_seg.py
```

Each prints `TOTAL FAILURES: 0`. `test_eal.py` first needs the Sobel operand pairs:
`cd hw/evoapprox_characterize && python sobel_operands.py pairs`. `test_bsds_bench.py` needs
the BSDS500 benchmark folder as its argument.

## Running

- Every script in `exp/` and every `gen/golden.py` starts with a `Usage:` line.
- The analysis scripts that take a `<work dir>` (`safe_psnr.py`, `make_figures.py`,
  `pareto_controls.py`) read `results/` and `hw/` from it: pass the repository root.
- The `.sbatch` files were written for a SLURM cluster; adjust the partition and module lines to
  yours. They take paths relative to the folder they are submitted from. Before submitting the
  HLS ones, set `VITIS_SETTINGS` to the `settings64.sh` of Vitis 2025.1 and `LM_LICENSE_FILE` to
  your AMD licence server.
- Generated files (HLS builds, golden vectors, operand pairs, compiled C models) are not committed;
  the scripts regenerate them.
