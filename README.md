# SMOC: cross-sensor deep pansharpening with training-free corrections

**English** | [한국어](README.ko.md)

**Contents:** [Results](#results) · [Method](#method) · [Installation](#installation) · [Data](#data) · [Usage](#usage) · [Reproducibility](#reproducibility) · [Repository layout](#layout) · [Citation](#citation) · [License and third-party material](#license) · [Authors](#authors)

Code and weights for the paper draft
**"Training-free band-ratio calibration and observation-consistent projection for cross-sensor deep pansharpening"**
(Byeonghyeon Lee, Kyeongchan Kim, Junhyun Song, Yunji Kim; Dongguk University; in preparation).

The repository contains:

- **SMOC**, a compact pansharpening network built on [SSA-MRN](https://doi.org/10.1109/JSTARS.2025.3543827) (1.87 M parameters, 39.1 GMAC at 256 × 256).
- Two **training-free corrections** that work with any pansharpening network without retraining:
  1. **Band-ratio calibration** for a sensor the network was not trained on.
  2. **Observation-consistent projection**: the MTF-blurred and decimated output equals the input MS image.
- Released weights for QuickBird (QB), Gaofen-2 (GF2) and WorldView-3 (WV3), three seeds each.

<a id="results"></a>

## Results

Reduced-resolution PanCollection test sets, 20 images per sensor, PSNR [dB] ↑ / SAM [°] ↓.
WV2 is never used for training; the WV3 weights are applied to it.
SMOC numbers are the mean of seeds 42, 43 and 44, with the projection on all sensors and calibration on WV2.

| Method | QB | GF2 | WV3 | WV2 (unseen) |
|---|---|---|---|---|
| SSA-MRN (our reproduction, 3 seeds) | 37.429 / 4.941 | 46.549 / 0.953 | 37.536 / 3.494 | 28.586 / 6.253 |
| **SMOC** | **38.364 / 4.497** | **49.475 / 0.708** | **39.107 / 2.864** | **32.006 / 4.954** |

The corrections also help other published networks. The table shows WV2 PSNR of frozen WV3 weights; no network is retrained:

| Method | None | Projection | Calibration | Both | Gain |
|---|---:|---:|---:|---:|---:|
| ADWM | 29.601 | 29.988 | 31.239 | **31.499** | +1.898 |
| ARConv | 29.853 | 29.988 | 31.947 | **32.023** | +2.169 |
| CANNet | 29.956 | 30.151 | 31.896 | **31.992** | +2.036 |
| FusionNet | 27.058 | 28.129 | 29.812 | **30.141** | +3.084 |
| U2Net | 30.497 | 30.917 | 32.158 | **32.246** | +1.749 |
| Mean | 29.393 | 29.834 | 31.410 | **31.580** | +2.187 |

With the corrections, U2Net and ARConv reach a higher WV2 PSNR than SMOC. The main contribution is therefore the corrections, not the network.
For comparisons with all baselines, see Table 1 of the paper.

<a id="method"></a>

## Method

### SMOC network ([`smoc/network.py`](smoc/network.py))

SMOC keeps the SSA-MRN layers (K = 4) and changes four things.

| Change | What it does |
|---|---|
| W2 branch | A second backbone path at half resolution, added in parallel to the original residual backbone. It uses `Conv2d(64,128,2,stride 2)`, eight residual blocks at 128 channels and `ConvTranspose2d(128,64,2,stride 2)`, and starts at zero output. |
| Matched internal resampling | Bilinear resampling inside the network is replaced by the operators used to build the data. Up-sampling uses the 23-tap interpolator. Down-sampling uses the sensor MTF blur followed by decimation. This adds no parameters. |
| Training loss | The loss is L1 + λ · (1 − cosine) per pixel, with λ = 1.2. A second L1 term on 2×-coarser pairs is added with weight 0.25 (scale-mixed training). |
| Factorization | Done after 120 epochs. The backbone 3×3 convolutions get rank-32 activation-aware SVD. The W2 3×3 convolutions get rank-384 CP decomposition (1×1 → depthwise 3×3 → 1×1). Training then continues for 30 more epochs. |

The SSA-MRN code itself is **not copied** into this repository. It is loaded from the authors' repository as a git submodule (`third_party/SSA-MRN`, pinned to commit `a4ca40e`).

### Training-free corrections ([`smoc/corrections.py`](smoc/corrections.py))

**Band-ratio calibration** is used when the target sensor differs from the training sensor.

- `r_train[b]` is the training-set ratio mean(LMS_b) / mean(PAN), stored in [`reference_stats/`](reference_stats).
- For each input scene, the scale is `t_b = r_train[b] · mean(PAN) / mean(LMS_b)`.
- The network receives `(PAN, t·LMS, t·MS)`, and its output is divided by `t`.
- No reference image is used.

**Observation-consistent projection** is applied as `Ŷ = Y + Dᵀ(DDᵀ)⁻¹(MS − D·Y)`.

- `D` is the ×4 Wald degradation of the **target** sensor: MTF blur, then decimation at phase 2.
- The system is solved with conjugate gradients: at most 10 iterations, tolerance 1e-8, float64, on the MS grid without a 5-pixel border.

Order of operations: calibrate → network → divide by `t` → project with the original MS.

<a id="installation"></a>

## Installation

```bash
git clone --recursive https://github.com/BIYONGHIYON/SMOC.git
cd SMOC
pip install -r requirements.txt
python scripts/download_weights.py
```

If you cloned without `--recursive`, run `git submodule update --init`.
Tested with Python 3.12 and PyTorch 2.x. A CUDA GPU is used automatically when available.

<a id="data"></a>

## Data

Download [PanCollection](https://github.com/liangjiandeng/PanCollection) and keep its folder layout:

```
<data-root>/
  QuickBird/   Training Dataset/train_qb.h5, valid_qb.h5
               Testing Dataset (ReducedData, H5 Format)/test_qb_multiExm1.h5
               Testing Dataset (FullData, H5 Format)/test_qb_OrigScale_multiExm1.h5
  Gaofen 2/    ... (gf2)
  WorldView 3/ ... (wv3)
  WorldView 2/ Testing Dataset (ReducedData, H5 Format)/test_wv2_multiExm1.h5   (test only)
```

<a id="usage"></a>

## Usage

**Evaluate** with three seeds; per-scene results go to JSON:

```bash
python scripts/evaluate.py --data-root <data-root> --sensor QB                 # QB, projection
python scripts/evaluate.py --data-root <data-root> --sensor WV3 --target WV2   # unseen WV2, calibration + projection
python scripts/evaluate.py --data-root <data-root> --sensor WV3 --target WV2 --no-calibration --no-projection   # ablation
python scripts/evaluate.py ... --full-resolution --out result.json             # add QNR on full-resolution data
```

**Python API.** The corrections wrap any model called as `net(pan, lms, ms)` with inputs divided by the sensor's maximum DN:

```python
from smoc.network import load_smoc
from smoc.corrections import correct

model, _ = load_smoc('weights/smoc_WV3_s42.pt')
net = correct(model, train_sensor='WV3', target_sensor='WV2')  # calibration + projection
fused = net(pan / 2047, lms / 2047, ms / 2047) * 2047           # PAN (N,1,H,W), LMS (N,8,H,W), MS (N,8,H/4,W/4)
```

To use the corrections with another network, pass that network instead of `model`. You need `reference_stats/<sensor>.json` for its training sensor; compute it with `scripts/compute_reference_stats.py`.

**Train** one sensor and seed. This takes about 120 + 30 epochs on one GPU:

```bash
python scripts/train.py --data-root <data-root> --sensor QB --seed 42 --work runs/QB_s42
```

<a id="reproducibility"></a>

## Reproducibility

- The released weights are the final SMOC checkpoints from the project repository [BIYONGHIYON/CtrS](https://github.com/BIYONGHIYON/CtrS), experiment `SSA-MRN/experiments/performance/90_dataset_matched_internal_resampling`, at commit `607638c`.
- The code here is a clean consolidation of that experiment chain (experiments 43 → 54 → 58 → 75 → 79 → 83 → 85/86 → 88 → 89 → 90, and 82 for calibration). It was checked against the original code:
  - All nine checkpoints load with `strict=True`.
  - Raw and corrected outputs on random inputs are **bit-identical** to the original code, including WV3 → WV2.
  - Initial weights, the factorization result and the coarse training pairs are also bit-identical.
  - Parameter counts: 1,873,210 used parameters for 4-band models and 1,893,542 for 8-band models.
  - [`tools/verify_against_ctrs.py`](tools/verify_against_ctrs.py) repeats this check.
- [`scripts/train.py`](scripts/train.py) re-implements the training recipe. Its model construction, coarse pairs and factorization match the original exactly, but the script has not yet been run end to end, and bitwise-identical GPU training is not guaranteed.
- The PSNR convention is per-band PSNR with peak 2047, averaged over bands. Other metrics follow the DLPan-Toolbox definitions ([`smoc/metrics.py`](smoc/metrics.py)).

<a id="layout"></a>

## Repository layout

```
smoc/           network.py  corrections.py  sensors.py  resampling.py  factorize.py  metrics.py
scripts/        evaluate.py  train.py  download_weights.py  compute_reference_stats.py
tools/          verify_against_ctrs.py
reference_stats/  QB.json  GF2.json  WV3.json      (r_train for band-ratio calibration)
weights/        SHA256SUMS                         (weights are in the GitHub release "weights-v1")
third_party/SSA-MRN   git submodule (official SSA-MRN code, not modified)
```

<a id="citation"></a>

## Citation

The paper is in preparation; citation information will be added here.
If you use this code, please also cite SSA-MRN and PanCollection:

```bibtex
@article{xu2025ssamrn,
  title   = {Spectral--Spatial Attention-Guided Multi-Resolution Network for Pansharpening},
  author  = {Xu, S. and Zhong, S. and Li, H. and Gong, C.},
  journal = {IEEE Journal of Selected Topics in Applied Earth Observations and Remote Sensing},
  volume  = {18}, pages = {7559--7571}, year = {2025},
  doi     = {10.1109/JSTARS.2025.3543827}
}
@article{deng2022benchmark,
  title   = {Machine Learning in Pansharpening: A Benchmark, from Shallow to Deep Networks},
  author  = {Deng, L.-J. and Vivone, G. and Paoletti, M. E. and Scarpa, G. and He, J. and Zhang, Y. and Chanussot, J. and Plaza, A.},
  journal = {IEEE Geoscience and Remote Sensing Magazine},
  volume  = {10}, number = {3}, pages = {279--315}, year = {2022},
  doi     = {10.1109/MGRS.2022.3187652}
}
```

<a id="license"></a>

## License and third-party material

- **This repository:** the code and the released weights are under the [MIT License](LICENSE); it does not cover the `third_party/SSA-MRN` submodule. Keep the copyright notice when you copy or modify them.
- **SSA-MRN** (`third_party/SSA-MRN`): this is the authors' code, included only as a submodule reference. Its repository has no license file, so its terms are set by its authors. The SSA-MRN paper is published under CC BY 4.0.
- **Released weights:** they were trained by us from scratch on PanCollection; no third-party weights are included. They contain parameters of layers defined in the SSA-MRN code.
- **PanCollection and DLPan-Toolbox:** the data are not redistributed. The metrics and the 23-tap interpolator are our own implementations of the published definitions.
- The comparison networks in the tables (FusionNet, U2Net, CANNet, ADWM, ARConv) are **not** part of this repository.
- Experiments on CAS500-1 imagery from the course project are not included.

<a id="authors"></a>

## Authors

Byeonghyeon Lee, Kyeongchan Kim, Junhyun Song (Department of Multimedia Engineering) and Yunji Kim (Department of Data Science), Dongguk University, Seoul, Korea.
This work was done as a 2026 capstone design project (종합설계1).

---

**English** | [한국어](README.ko.md)
