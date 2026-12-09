# SMOC: 학습 없이 붙이는 보정을 갖춘 교차 센서 딥러닝 팬샤프닝

[English](README.md) | **한국어**

**목차:** [결과](#results) · [방법](#method) · [설치](#installation) · [데이터](#data) · [사용법](#usage) · [재현성](#reproducibility) · [저장소 구성](#layout) · [인용](#citation) · [라이선스와 제3자 자료](#license) · [저자](#authors)

논문 초안 **"Training-free band-ratio calibration and observation-consistent projection for cross-sensor deep pansharpening"**의 코드와 가중치입니다.
저자는 이병현, 김경찬, 송준현, 김윤지(동국대학교)이며, 논문은 작성 중입니다.

이 저장소에는 다음이 들어 있습니다.

- **SMOC**: [SSA-MRN](https://doi.org/10.1109/JSTARS.2025.3543827)을 바탕으로 한 경량 팬샤프닝 모델입니다. 파라미터는 187만 개이고, 256 × 256 입력에서 39.1 GMAC입니다.
- **학습 없이 붙이는 보정 두 가지**: 어떤 팬샤프닝 모델에도 재학습 없이 붙일 수 있습니다.
  1. **밴드 비율 보정**: 학습하지 않은 센서의 영상에 씁니다.
  2. **관측 일치 사영**: 출력을 MTF 블러하고 솎으면 입력 MS와 같아지도록 맞춥니다.
- QuickBird(QB), Gaofen-2(GF2), WorldView-3(WV3) 가중치를 센서별 3시드씩 공개합니다.

<a id="results"></a>

## 결과

PanCollection 축소 해상도(RR) test 세트 결과입니다. 센서마다 20장이고, 값은 PSNR [dB] ↑ / SAM [°] ↓입니다.
WV2는 학습에 쓰지 않았고, WV3 가중치를 그대로 적용했습니다.
SMOC 값은 seed 42·43·44의 평균입니다. 모든 센서에 사영을 적용했고, WV2에는 밴드 비율 보정도 적용했습니다.

| 방법 | QB | GF2 | WV3 | WV2 (미학습) |
|---|---|---|---|---|
| SSA-MRN (우리 재현, 3시드) | 37.429 / 4.941 | 46.549 / 0.953 | 37.536 / 3.494 | 28.586 / 6.253 |
| **SMOC** | **38.364 / 4.497** | **49.475 / 0.708** | **39.107 / 2.864** | **32.006 / 4.954** |

두 보정은 다른 공개 모델에도 효과가 있습니다. 아래 표는 WV3 가중치를 고정한 채 WV2에서 잰 PSNR입니다. 어떤 모델도 다시 학습하지 않았습니다.

| 방법 | 보정 없음 | 사영만 | 밴드 비율 보정만 | 둘 다 | 향상 |
|---|---:|---:|---:|---:|---:|
| ADWM | 29.601 | 29.988 | 31.239 | **31.499** | +1.898 |
| ARConv | 29.853 | 29.988 | 31.947 | **32.023** | +2.169 |
| CANNet | 29.956 | 30.151 | 31.896 | **31.992** | +2.036 |
| FusionNet | 27.058 | 28.129 | 29.812 | **30.141** | +3.084 |
| U2Net | 30.497 | 30.917 | 32.158 | **32.246** | +1.749 |
| 평균 | 29.393 | 29.834 | 31.410 | **31.580** | +2.187 |

보정을 붙이면 WV2에서 U2Net과 ARConv가 SMOC보다 PSNR이 높습니다. 그래서 이 연구의 핵심 기여는 모델이 아니라 보정입니다.
모든 비교 모델과의 결과는 논문의 Table 1에 있습니다.

<a id="method"></a>

## 방법

### SMOC 모델 ([`smoc/network.py`](smoc/network.py))

SSA-MRN의 층(K = 4)은 그대로 두고, 네 가지를 바꿨습니다.

| 변경 | 내용 |
|---|---|
| W2 갈래 | 절반 해상도에서 도는 두 번째 백본 경로를 원래 잔차 백본과 나란히 더했습니다. `Conv2d(64,128,2,stride 2)`, 128채널 잔차 블록 8개, `ConvTranspose2d(128,64,2,stride 2)`로 이루어지며, 학습 시작 시 출력이 0입니다. |
| 데이터에 맞춘 내부 축소·확대 | 모델 안의 bilinear 축소·확대를 데이터셋을 만들 때 쓴 연산으로 바꿨습니다. 확대는 23탭 보간, 축소는 센서 MTF 블러 뒤 솎음입니다. 파라미터는 늘지 않습니다. |
| 학습 손실 | 손실은 L1 + λ · 화소별 (1 − 코사인)이고 λ = 1.2입니다. 2배 거친 학습 쌍의 L1을 가중치 0.25로 더했습니다(축척 혼합 학습). |
| 분해 | 120에폭 학습 뒤에 합니다. 백본의 3×3 합성곱은 활성값을 고려한 rank 32 SVD로, W2의 3×3 합성곱은 rank 384 CP 분해(1×1 → depthwise 3×3 → 1×1)로 바꿉니다. 그 뒤 30에폭을 더 학습합니다. |

SSA-MRN 코드는 이 저장소에 **복사하지 않았습니다**. 저자 저장소를 git 하위 모듈(`third_party/SSA-MRN`, 커밋 `a4ca40e` 고정)로 불러옵니다.

### 학습 없이 붙이는 보정 ([`smoc/corrections.py`](smoc/corrections.py))

**밴드 비율 보정**은 시험 센서가 학습 센서와 다를 때 씁니다.

- `r_train[b]`는 학습 세트의 mean(LMS_b) / mean(PAN)이고, [`reference_stats/`](reference_stats)에 저장돼 있습니다.
- 입력 장면마다 `t_b = r_train[b] · mean(PAN) / mean(LMS_b)`를 계산합니다.
- 모델에는 `(PAN, t·LMS, t·MS)`를 넣고, 출력을 `t`로 나눕니다.
- 참값 영상은 쓰지 않습니다.

**관측 일치 사영**은 `Ŷ = Y + Dᵀ(DDᵀ)⁻¹(MS − D·Y)`입니다.

- `D`는 **시험 센서**의 4배 Wald 열화로, MTF 블러 뒤 phase 2에서 솎습니다.
- 연립방정식은 켤레기울기법으로 풉니다. 최대 10회 반복, 허용오차 1e-8, float64이고, MS 격자에서 테두리 5화소를 뺀 영역만 씁니다.

적용 순서는 밴드 비율 보정 → 모델 → `t`로 나누기 → 원래 MS로 사영입니다.

<a id="installation"></a>

## 설치

```bash
git clone --recursive https://github.com/BIYONGHIYON/SMOC.git
cd SMOC
pip install -r requirements.txt
python scripts/download_weights.py
```

`--recursive` 없이 받았다면 `git submodule update --init`을 실행하세요.
Python 3.12와 PyTorch 2.x에서 확인했습니다. CUDA GPU가 있으면 자동으로 씁니다.

<a id="data"></a>

## 데이터

[PanCollection](https://github.com/liangjiandeng/PanCollection)을 받아 원래 폴더 구조를 그대로 둡니다.

```
<data-root>/
  QuickBird/   Training Dataset/train_qb.h5, valid_qb.h5
               Testing Dataset (ReducedData, H5 Format)/test_qb_multiExm1.h5
               Testing Dataset (FullData, H5 Format)/test_qb_OrigScale_multiExm1.h5
  Gaofen 2/    ... (gf2)
  WorldView 3/ ... (wv3)
  WorldView 2/ Testing Dataset (ReducedData, H5 Format)/test_wv2_multiExm1.h5   (시험용만)
```

<a id="usage"></a>

## 사용법

**평가**는 3시드로 하며, 장면별 결과를 JSON으로 저장할 수 있습니다.

```bash
python scripts/evaluate.py --data-root <data-root> --sensor QB                 # QB, 사영
python scripts/evaluate.py --data-root <data-root> --sensor WV3 --target WV2   # 미학습 WV2, 밴드 비율 보정 + 사영
python scripts/evaluate.py --data-root <data-root> --sensor WV3 --target WV2 --no-calibration --no-projection   # 보정 없음
python scripts/evaluate.py ... --full-resolution --out result.json             # 원해상도 QNR 추가
```

**Python에서 쓰기.** 보정은 `net(pan, lms, ms)`로 부르는 모델이면 무엇이든 감쌀 수 있습니다. 입력은 센서 최대 DN으로 나눠 넣습니다.

```python
from smoc.network import load_smoc
from smoc.corrections import correct

model, _ = load_smoc('weights/smoc_WV3_s42.pt')
net = correct(model, train_sensor='WV3', target_sensor='WV2')  # 밴드 비율 보정 + 사영
fused = net(pan / 2047, lms / 2047, ms / 2047) * 2047           # PAN (N,1,H,W), LMS (N,8,H,W), MS (N,8,H/4,W/4)
```

다른 모델에 보정을 붙이려면 `model` 자리에 그 모델을 넣으면 됩니다. 그 모델의 학습 센서에 해당하는 `reference_stats/<sensor>.json`이 필요하며, `scripts/compute_reference_stats.py`로 만들 수 있습니다.

**학습**은 센서 하나, 시드 하나 단위로 합니다. GPU 한 장에서 120 + 30에폭이 걸립니다.

```bash
python scripts/train.py --data-root <data-root> --sensor QB --seed 42 --work runs/QB_s42
```

<a id="reproducibility"></a>

## 재현성

- 공개 가중치는 프로젝트 저장소 [BIYONGHIYON/CtrS](https://github.com/BIYONGHIYON/CtrS)의 커밋 `607638c`, 실험 `SSA-MRN/experiments/performance/90_dataset_matched_internal_resampling`에 있는 최종 SMOC 체크포인트입니다.
- 이 저장소의 코드는 그 실험 사슬(43 → 54 → 58 → 75 → 79 → 83 → 85/86 → 88 → 89 → 90, 보정은 82)을 하나로 정리한 것입니다. 원래 코드와 다음을 대조했습니다.
  - 체크포인트 9개가 모두 `strict=True`로 불러와집니다.
  - 무작위 입력에서 보정 전 출력과 보정 후 출력이 원래 코드와 **비트 단위로 같습니다**. WV3 → WV2도 포함합니다.
  - 초기 가중치, 분해 결과, 거친 학습 쌍도 비트 단위로 같습니다.
  - 사용 파라미터는 4밴드 모델이 1,873,210개, 8밴드 모델이 1,893,542개입니다.
  - [`tools/verify_against_ctrs.py`](tools/verify_against_ctrs.py)로 이 대조를 다시 할 수 있습니다.
- [`scripts/train.py`](scripts/train.py)는 학습 절차를 다시 구현한 것입니다. 모델 구성, 거친 쌍, 분해는 원래와 정확히 같지만, 스크립트 전체를 끝까지 실행해 보지는 않았으며 GPU 학습 결과가 비트 단위로 같다고 보장하지도 않습니다.
- PSNR은 밴드별로 최대값 2047을 기준으로 계산해 평균한 값입니다. 다른 지표는 DLPan-Toolbox의 정의를 따릅니다([`smoc/metrics.py`](smoc/metrics.py)).

<a id="layout"></a>

## 저장소 구성

```
smoc/           network.py  corrections.py  sensors.py  resampling.py  factorize.py  metrics.py
scripts/        evaluate.py  train.py  download_weights.py  compute_reference_stats.py
tools/          verify_against_ctrs.py
reference_stats/  QB.json  GF2.json  WV3.json      (밴드 비율 보정용 r_train)
weights/        SHA256SUMS                         (가중치는 GitHub 릴리스 "weights-v1"에 있음)
third_party/SSA-MRN   git 하위 모듈 (SSA-MRN 공식 코드, 수정하지 않음)
```

<a id="citation"></a>

## 인용

논문은 작성 중이며, 인용 정보는 나중에 추가합니다.
이 코드를 쓴다면 SSA-MRN과 PanCollection도 인용해 주세요.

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

## 라이선스와 제3자 자료

- **이 저장소**: 코드와 공개 가중치는 [MIT 라이선스](LICENSE)를 따릅니다. 하위 모듈 `third_party/SSA-MRN`에는 적용되지 않습니다. 복사하거나 고쳐 쓸 때 저작권 표시를 남겨 주세요.
- **SSA-MRN** (`third_party/SSA-MRN`): 원저자의 코드로, 하위 모듈로 가리키기만 합니다. 원 저장소에 라이선스 파일이 없으므로 이용 조건은 원저자가 정합니다. SSA-MRN 논문은 CC BY 4.0으로 공개됐습니다.
- **공개 가중치**: PanCollection으로 우리가 처음부터 학습했으며, 제3자 가중치는 들어 있지 않습니다. 다만 SSA-MRN 코드가 정의한 층의 파라미터를 포함합니다.
- **PanCollection과 DLPan-Toolbox**: 데이터는 재배포하지 않습니다. 지표와 23탭 보간은 공개된 정의를 보고 우리가 직접 구현했습니다.
- 표에 나온 비교 모델(FusionNet, U2Net, CANNet, ADWM, ARConv)은 이 저장소에 **들어 있지 않습니다**.
- 종합설계 과정에서 한 CAS500-1 영상 실험은 포함하지 않았습니다.

<a id="authors"></a>

## 저자

이병현, 김경찬, 송준현(멀티미디어공학과), 김윤지(데이터사이언스학과), 동국대학교.
2026년 종합설계1 과제로 수행했습니다.

---

[English](README.md) | **한국어**
