# Training-free corrections for cross-sensor deep pansharpening

**English** | [한국어](README.ko.md)

**Contents:** [Overview](#overview) · [Band-ratio calibration](#calibration) · [Observation-consistent projection](#projection) · [Use with your network](#your-network) · [Results](#results) · [SMOC](#smoc) · [Usage](#usage) · [Citation](#citation) · [License](#license)

Code for the paper *"Training-free band-ratio calibration and observation-consistent projection for cross-sensor deep pansharpening"* (submitted to *Remote Sensing Letters*, December 2026)
by Byeonghyeon Lee, Yunji Kim, Kyeongchan Kim and Junhyun Song (Dongguk University).

**Our main contribution is two training-free corrections.** You can attach them to most pansharpening networks when you apply the network to a new sensor or dataset. No retraining and no reference image are needed:

1. **Band-ratio calibration** matches the band/PAN brightness ratios of a new sensor to those the network was trained on.
2. **Observation-consistent projection** reduces the mismatch between the degraded output and the observed MS image on the interior sampling grid.

**SMOC** is our improved version of [SSA-MRN](https://doi.org/10.1109/JSTARS.2025.3543827). It serves only as the network for demonstrating the corrections and is described briefly [at the bottom](#smoc).

<a id="overview"></a>

## Overview

![Pipeline of the two corrections](docs/figures/pipeline_en.png)

A network trained on one sensor, for example WorldView-3, often loses accuracy on another sensor, for example WorldView-2. The corrections wrap the trained network $`f`$ without changing its weights.

Notation:
- $`P`$: PAN image.
- $`M`$: low-resolution MS image.
- $`L`$: $`M`$ up-sampled to the PAN size.
- $`b`$: band index.
- $`\odot`$ and $`\oslash`$: band-wise multiplication and division.

The corrected output is

```math
\hat{Y} \;=\; \Pi_M\!\left( f\!\left(P,\; t \odot L,\; t \odot M\right) \oslash t \right).
```

Here $`t`$ is the band-ratio scale and $`\Pi_M`$ is the projection onto images consistent with $`M`$.

<a id="calibration"></a>

## Correction 1: band-ratio calibration

Each sensor has its own spectral response, so the brightness of each MS band relative to PAN differs between sensors. A network learns the ratios of its training sensor implicitly. On a new sensor it therefore injects PAN details with the wrong strength and color.

**Training statistics.** Computed once from the *inputs* of the training set, with $`n`$ indexing training patches and $`x`$ indexing pixels:

```math
r_b \;=\; \frac{\sum_{n}\sum_{x} L^{(n)}_b(x)}{\sum_{n}\sum_{x} P^{(n)}(x)} .
```

**Per-scene scale.** For each test scene, with $`\bar{P}`$ and $`\bar{L}_b`$ the scene means:

```math
t_b \;=\; r_b \,\frac{\bar{P}}{\bar{L}_b},
\qquad\text{so that}\qquad
\frac{\overline{t_b L_b}}{\bar{P}} \;=\; r_b .
```

The network receives $`(P,\, t \odot L,\, t \odot M)`$, and each output band is divided by $`t_b`$ to restore the original brightness.

- It uses only the input scene and $`r`$; no reference image.
- It applies only when the target sensor differs from the training sensor, and the two sensors must have corresponding bands.
- The values of $`r`$ for QB, GF2 and WV3 are in [`reference_stats/`](reference_stats). Compute them for your own training set with [`scripts/compute_reference_stats.py`](scripts/compute_reference_stats.py).

<a id="projection"></a>

## Correction 2: observation-consistent projection

If the output $`Y`$ is correct, degrading it the way the sensor does should give back the input MS image. The degradation is

```math
D \;=\; S_{4} \circ H ,
```

where $`H`$ is the per-band MTF blur of the **target** sensor (a Gaussian matched to the sensor's Nyquist gain) and $`S_4`$ is decimation by 4 (phase 2, the PanCollection grid). In practice $`DY \neq M`$. The projection makes the smallest change to $`Y`$ that removes this mismatch:

```math
\hat{Y} \;=\; \arg\min_{X}\ \lVert X - Y \rVert_2^2 \quad \text{s.t.}\quad DX = M
\qquad\Longrightarrow\qquad
\hat{Y} \;=\; Y + D^{\top}\!\left(DD^{\top}\right)^{-1}\!\left(M - DY\right).
```

Properties:
- For the exact projection, $`D\hat{Y} = M`$ on the interior MS grid. The implementation uses a capped iterative solve.
- Only the part of $`Y`$ that is visible at the MS scale changes. Spatial details invisible to $`D`$ are kept.
- The exact projection is idempotent: $`\Pi_M(\Pi_M(Y)) = \Pi_M(Y)`$.

Implementation ([`smoc/corrections.py`](smoc/corrections.py)):
- $`DD^{\top}`$ is a convolution on the MS grid (the stride-4 samples of the kernel autocorrelation).
- The system is solved with conjugate gradients: at most 10 iterations, relative tolerance $`10^{-8}`$, float64.
- A 5-pixel border of the MS grid is excluded.
- $`D^{\top}`$ is applied with an FFT.
- The projection has no parameters. It applies to every output, including the training sensor.

<a id="your-network"></a>

## Use with your network

Any network called as `net(pan, lms, ms)` can be wrapped. Inputs are divided by the sensor's maximum DN (2047 for QB, WV2 and WV3; 1023 for GF2):

```python
from smoc.corrections import correct

# net: your trained network (trained on WV3); inputs are torch tensors
# pan (N,1,H,W), lms (N,B,H,W), ms (N,B,H/4,W/4)
fixed = correct(net, train_sensor='WV3', target_sensor='WV2')  # calibration + projection
fused = fixed(pan / 2047, lms / 2047, ms / 2047) * 2047
```

Other options:
- `correct(..., calibrate=False)` or `project=False` turns off one correction.
- `BandRatioCalibration` and `ObservationProjection` in [`smoc/corrections.py`](smoc/corrections.py) can also be used separately.
- For another sensor, add its band count, maximum DN and MTF gains to `SENSORS` in [`smoc/sensors.py`](smoc/sensors.py).

<a id="results"></a>

## Results

### Five published networks on an unseen sensor

All five networks use their WV3 weights, frozen, and are tested on the WV2 reduced-resolution test set (20 images). None is retrained.

![WV2 PSNR of five networks with and without the corrections](docs/figures/plugin_psnr_en.png)

| Network | None | Projection only | Calibration only | Both | Gain |
|---|---:|---:|---:|---:|---:|
| ADWM | 29.601 | 29.988 | 31.239 | **31.499** | +1.898 |
| ARConv | 29.853 | 29.988 | 31.947 | **32.023** | +2.169 |
| CANNet | 29.956 | 30.151 | 31.896 | **31.992** | +2.036 |
| FusionNet | 27.058 | 28.129 | 29.812 | **30.141** | +3.084 |
| U2Net | 30.497 | 30.917 | 32.158 | **32.246** | +1.749 |
| **Mean** | 29.393 | 29.834 | 31.410 | **31.580** | **+2.187** |

PSNR [dB], per-band peak 2047, averaged over bands. Each correction improves every network on its own, and the combination is best for all five. Calibration gives most of the gain.
SMOC with both corrections reaches 32.006 dB (SAM 4.954°); without calibration it drops to 29.811 dB.

### Example: five networks on one WV2 image

![Five networks on WV2 test image 7, without corrections and with both corrections](docs/figures/wv2_five_networks_en.png)

WV2 test image 7 with the five networks above (WV3 weights, frozen). The first row has no correction and the second row uses both corrections; the last two rows are the absolute error averaged over the eight bands, on one colour scale. Image 7 is the lower of the two middle-ranked scenes by mean PSNR gain across the five networks (2.29 dB). All colour images share one stretch, set by the 1st and 99th percentiles of the reference, so brightness and colour errors stay visible. On this image the corrections lower the mean absolute error by 19–36%, at edges as well as in flat areas. Uncorrected FusionNet is off by up to 58.6 DN in band mean; with both corrections no network is off by more than 2.2 DN.

### Example: band-ratio calibration on WV2

![Band-ratio calibration example on WV2](docs/figures/calibration_example_en.png)

With calibration, roof edges and shadows become sharp, as in the reference.

---

<a id="smoc"></a>

## SMOC (demonstration network)

SMOC is an improved [SSA-MRN](https://doi.org/10.1109/JSTARS.2025.3543827). It keeps the SSA-MRN layers and changes four things:

- **Half-resolution branch (W2):** a second backbone path at half resolution, added in parallel.
- **Matched internal resampling:** 23-tap interpolation for up-sampling and sensor-MTF blur with decimation for down-sampling, replacing the bilinear resampling.
- **Training loss:** L1 plus a per-pixel spectral (cosine) loss with $`\lambda = 1.2`$, and an L1 term on 2×-coarser pairs with weight 0.25 (scale-mixed training).
- **Factorization:** after 120 epochs the convolutions are factorized (rank-32 SVD and rank-384 CP), followed by 30 more epochs.

The model has 1.87 M parameters and needs 39.1 GMAC at 256 × 256. Released weights cover QB, GF2 and WV3, three seeds each.
The SSA-MRN code is not copied into this repository. It is loaded from the authors' repository as the git submodule `third_party/SSA-MRN`, pinned to commit `a4ca40e`.

<a id="usage"></a>

## Usage

```bash
git clone --recursive https://github.com/BIYONGHIYON/SMOC.git && cd SMOC
pip install -r requirements.txt
python scripts/download_weights.py                     # 9 weight files, SHA-256 checked
```

Data: [PanCollection](https://github.com/liangjiandeng/PanCollection) with its original folder layout (`QuickBird/`, `Gaofen 2/`, `WorldView 3/`, `WorldView 2/`).

```bash
python scripts/evaluate.py --data-root <data-root> --sensor QB                 # trained sensor (projection)
python scripts/evaluate.py --data-root <data-root> --sensor WV3 --target WV2   # unseen sensor (calibration + projection)
python scripts/evaluate.py ... --no-calibration --no-projection                # without the corrections
python scripts/train.py --data-root <data-root> --sensor QB --seed 42 --work runs/QB_s42
```

Notes:
- The released weights are the final checkpoints from the project repository [CtrS](https://github.com/BIYONGHIYON/CtrS) (experiment 90; the weight files are also in its release `weights-final`). This code reproduces their outputs bit for bit; see [`tools/verify_against_ctrs.py`](tools/verify_against_ctrs.py).
- `train.py` is a clean re-implementation of the training recipe and has not yet been run end to end.

The development checkpoints for models A and B are available in the [CtrS Table 3 release](https://github.com/BIYONGHIYON/CtrS/releases/tag/rsl-table3-weights-v1). The [experiment 92 evaluation records](https://github.com/BIYONGHIYON/CtrS/tree/c03a1b325b1140c635b0a2b21caedc965c8e32a8/SSA-MRN/experiments/performance/92_cross_model_calibration_projection) contain the per-scene metrics and evaluation script for the five comparison networks.

<a id="citation"></a>

## Citation

The paper has been submitted to *Remote Sensing Letters* (December 2026) and is not yet published; its citation will be added here once it is. Until then, please cite the code archive on Zenodo ([10.5281/zenodo.25018429](https://doi.org/10.5281/zenodo.25018429)), together with SSA-MRN and PanCollection:

```bibtex
@misc{lee2026smoc,
  title   = {{SMOC}: Training-Free Band-Ratio Calibration and Observation-Consistent Projection for Cross-Sensor Deep Pansharpening},
  author  = {Lee, B. and Kim, Y. and Kim, K. and Song, J.},
  year    = {2026},
  note    = {Software, version v1.0.1},
  publisher = {Zenodo},
  doi     = {10.5281/zenodo.25018429}
}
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

## License

- The code and the released weights are under the [MIT License](LICENSE).
- The SSA-MRN submodule (`third_party/SSA-MRN`) is not covered. It is the authors' code and remains under the terms they set; their repository has no license file.
- PanCollection data are not redistributed.
- The five comparison networks are not included in this repository.

---

**English** | [한국어](README.ko.md)
