# 교차 센서 딥러닝 팬샤프닝을 위한 학습 없는 보정

[English](README.md) | **한국어**

**목차:** [개요](#overview) · [밴드 비율 보정](#calibration) · [관측 일치 사영](#projection) · [내 모델에 붙이기](#your-network) · [결과](#results) · [SMOC](#smoc) · [사용법](#usage) · [인용](#citation) · [라이선스](#license)

논문 *"Training-free band-ratio calibration and observation-consistent projection for cross-sensor deep pansharpening"* 의 코드입니다. 이 논문은 *Remote Sensing Letters*에 투고했습니다(2026년 12월).
저자는 이병현, 김윤지, 김경찬, 송준현(동국대학교)입니다.

**우리 팀의 핵심 기여는 학습 없이 붙이는 두 가지 보정입니다.** 학습된 모델을 새로운 센서나 데이터셋에 적용할 때, 대부분의 팬샤프닝 모델에 그대로 붙여 쓸 수 있습니다. 재학습도, 정답 영상도 필요 없습니다.

1. **밴드 비율 보정**은 새 센서의 밴드/PAN 밝기 비율을 모델이 학습한 센서의 비율에 맞춥니다.
2. **관측 일치 사영**은 센서처럼 열화한 출력과 관측 MS의 내부 격자에서 차이를 줄입니다.

**SMOC**는 [SSA-MRN](https://doi.org/10.1109/JSTARS.2025.3543827)을 개선한 모델입니다. 두 보정을 보여 주기 위한 모델일 뿐이며, [맨 아래](#smoc)에 간단히 설명합니다.

<a id="overview"></a>

## 개요

![두 보정의 처리 순서](docs/figures/pipeline_ko.png)

한 센서(예: WorldView-3)로 학습한 모델은 다른 센서(예: WorldView-2)에서 정확도가 떨어지는 경우가 많습니다. 두 보정은 학습된 모델 $`f`$의 가중치를 바꾸지 않고, 모델의 앞뒤를 감쌉니다.

기호는 다음과 같습니다.
- $`P`$: PAN 영상
- $`M`$: 저해상도 MS 영상
- $`L`$: $`M`$을 PAN 크기로 확대한 영상
- $`b`$: 밴드 번호
- $`\odot`$, $`\oslash`$: 밴드별 곱셈과 나눗셈

보정한 출력은 다음과 같습니다.

```math
\hat{Y} \;=\; \Pi_M\!\left( f\!\left(P,\; t \odot L,\; t \odot M\right) \oslash t \right).
```

여기서 $`t`$는 밴드 비율 배율이고, $`\Pi_M`$은 $`M`$과 일치하는 영상들로의 사영입니다.

<a id="calibration"></a>

## 보정 1: 밴드 비율 보정

센서마다 분광 응답이 달라서, PAN 대비 각 MS 밴드의 밝기 비율도 센서마다 다릅니다. 모델은 학습 센서의 이 비율을 암묵적으로 배웁니다. 그래서 새 센서에 적용하면 PAN의 세부를 잘못된 세기와 색으로 넣게 됩니다.

**학습 통계.** 학습 세트의 *입력*만으로 한 번 계산합니다. $`n`$은 학습 패치, $`x`$는 화소 위치입니다.

```math
r_b \;=\; \frac{\sum_{n}\sum_{x} L^{(n)}_b(x)}{\sum_{n}\sum_{x} P^{(n)}(x)} .
```

**장면별 배율.** 시험 장면마다 계산합니다. $`\bar{P}`$와 $`\bar{L}_b`$는 그 장면의 평균입니다.

```math
t_b \;=\; r_b \,\frac{\bar{P}}{\bar{L}_b},
\qquad\text{그러면}\qquad
\frac{\overline{t_b L_b}}{\bar{P}} \;=\; r_b .
```

모델에는 $`(P,\, t \odot L,\, t \odot M)`$을 넣고, 출력의 각 밴드를 $`t_b`$로 나눠 원래 밝기로 되돌립니다.

- 입력 장면과 $`r`$만 쓰고, 정답 영상은 쓰지 않습니다.
- 시험 센서가 학습 센서와 다를 때만 적용하며, 두 센서의 밴드가 서로 대응해야 합니다.
- QB, GF2, WV3의 $`r`$ 값은 [`reference_stats/`](reference_stats)에 있습니다. 다른 학습 세트의 값은 [`scripts/compute_reference_stats.py`](scripts/compute_reference_stats.py)로 계산합니다.

<a id="projection"></a>

## 보정 2: 관측 일치 사영

출력 $`Y`$가 올바르다면, 센서와 같은 방식으로 열화했을 때 입력 MS가 나와야 합니다. 열화 연산은 다음과 같습니다.

```math
D \;=\; S_{4} \circ H .
```

$`H`$는 **시험 센서**의 밴드별 MTF 블러(센서의 나이퀴스트 이득에 맞춘 가우시안)이고, $`S_4`$는 4배 솎음(phase 2, PanCollection 격자)입니다. 실제로는 $`DY \neq M`$입니다. 사영은 이 어긋남을 없애는 가장 작은 변화를 $`Y`$에 더합니다.

```math
\hat{Y} \;=\; \arg\min_{X}\ \lVert X - Y \rVert_2^2 \quad \text{s.t.}\quad DX = M
\qquad\Longrightarrow\qquad
\hat{Y} \;=\; Y + D^{\top}\!\left(DD^{\top}\right)^{-1}\!\left(M - DY\right).
```

성질은 다음과 같습니다.
- 정확한 사영은 MS 내부 격자에서 $`D\hat{Y} = M`$를 만족하며, 구현에서는 반복 횟수를 제한해 근사합니다.
- $`Y`$ 가운데 MS 축척에서 보이는 부분만 바뀌고, $`D`$로 보이지 않는 공간 세부는 그대로 남습니다.
- 두 번 적용해도 결과가 같습니다: $`\Pi_M(\Pi_M(Y)) = \Pi_M(Y)`$.

구현([`smoc/corrections.py`](smoc/corrections.py))은 다음과 같습니다.
- $`DD^{\top}`$는 MS 격자 위의 합성곱입니다(커널 자기상관을 4칸 간격으로 뽑은 값).
- 연립방정식은 켤레기울기법으로 풉니다. 최대 10회 반복, 상대 허용오차 $`10^{-8}`$, float64입니다.
- MS 격자의 테두리 5화소는 제외합니다.
- $`D^{\top}`$는 FFT로 계산합니다.
- 사영에는 파라미터가 없으며, 학습 센서를 포함한 모든 출력에 적용합니다.

<a id="your-network"></a>

## 내 모델에 붙이기

`net(pan, lms, ms)` 형태로 부르는 모델이면 무엇이든 감쌀 수 있습니다. 입력은 센서 최대 DN(QB·WV2·WV3는 2047, GF2는 1023)으로 나눠 넣습니다.

```python
from smoc.corrections import correct

# net: 학습된 모델(WV3로 학습), 입력은 torch 텐서
# pan (N,1,H,W), lms (N,B,H,W), ms (N,B,H/4,W/4)
fixed = correct(net, train_sensor='WV3', target_sensor='WV2')  # 밴드 비율 보정 + 사영
fused = fixed(pan / 2047, lms / 2047, ms / 2047) * 2047
```

그 밖의 사용법입니다.
- `correct(..., calibrate=False)` 또는 `project=False`로 보정 하나를 끌 수 있습니다.
- [`smoc/corrections.py`](smoc/corrections.py)의 `BandRatioCalibration`과 `ObservationProjection`을 따로 쓸 수도 있습니다.
- 다른 센서를 쓰려면 [`smoc/sensors.py`](smoc/sensors.py)의 `SENSORS`에 밴드 수, 최대 DN, MTF 이득을 추가합니다.

<a id="results"></a>

## 결과

### 처음 보는 센서에서 공개 모델 5개

다섯 모델 모두 WV3 가중치를 고정한 채 WV2 축소 해상도 test 세트(20장)에서 시험했습니다. 어떤 모델도 다시 학습하지 않았습니다.

![보정 전후 다섯 모델의 WV2 PSNR](docs/figures/plugin_psnr_ko.png)

| 모델 | 보정 없음 | 사영만 | 밴드 비율 보정만 | 둘 다 | 향상 |
|---|---:|---:|---:|---:|---:|
| ADWM | 29.601 | 29.988 | 31.239 | **31.499** | +1.898 |
| ARConv | 29.853 | 29.988 | 31.947 | **32.023** | +2.169 |
| CANNet | 29.956 | 30.151 | 31.896 | **31.992** | +2.036 |
| FusionNet | 27.058 | 28.129 | 29.812 | **30.141** | +3.084 |
| U2Net | 30.497 | 30.917 | 32.158 | **32.246** | +1.749 |
| **평균** | 29.393 | 29.834 | 31.410 | **31.580** | **+2.187** |

PSNR [dB]은 밴드별로 최대값 2047을 기준으로 계산해 평균한 값입니다. 두 보정은 각각 따로 써도 모든 모델을 개선하고, 둘을 함께 쓰면 다섯 모델 모두에서 가장 좋습니다. 향상의 대부분은 밴드 비율 보정에서 나옵니다.
SMOC는 두 보정을 모두 붙이면 32.006 dB(SAM 4.954°)이고, 밴드 비율 보정을 빼면 29.811 dB로 떨어집니다.

### 예시: WV2 영상 한 장에서 모델 5개

![WV2 test 영상 7에서 다섯 모델의 보정 전후](docs/figures/wv2_five_networks_ko.png)

위 다섯 모델(WV3 가중치 고정)을 WV2 test 영상 7에 적용한 결과입니다. 첫째 줄은 보정 없음, 둘째 줄은 두 보정을 함께 쓴 결과이고, 아래 두 줄은 8개 밴드 평균 절대 오차를 같은 색 범위로 그린 것입니다. 영상 7은 다섯 모델의 평균 PSNR 향상(2.29 dB)을 기준으로 정렬했을 때 중앙의 두 장면 중 낮은 쪽입니다. 모든 컬러 영상은 정답의 1·99 백분위로 정한 같은 범위로 표시해서 밝기와 색의 차이가 그대로 보입니다. 이 영상에서 두 보정은 평균 절대 오차를 19–36% 줄였고, 경계와 평탄한 영역에서 모두 줄었습니다. 보정 없는 FusionNet은 밴드 평균이 최대 58.6 DN 틀어지지만, 두 보정을 쓰면 다섯 모델 모두 2.2 DN 이하입니다.

### 예시: WV2에서의 밴드 비율 보정

![WV2 밴드 비율 보정 예시](docs/figures/calibration_example_ko.png)

밴드 비율 보정을 하면 지붕 모서리와 그림자가 정답처럼 또렷해집니다.

---

<a id="smoc"></a>

## SMOC (시연용 모델)

SMOC는 [SSA-MRN](https://doi.org/10.1109/JSTARS.2025.3543827)을 개선한 모델입니다. SSA-MRN의 층은 그대로 두고 네 가지를 바꿨습니다.

- **절반 해상도 갈래(W2)**: 절반 해상도에서 도는 두 번째 백본 경로를 나란히 더했습니다.
- **데이터에 맞춘 내부 축소·확대**: bilinear 대신 확대는 23탭 보간, 축소는 센서 MTF 블러 뒤 솎음을 씁니다.
- **학습 손실**: L1에 화소별 분광(코사인) 손실을 $`\lambda = 1.2`$로 더하고, 2배 거친 학습 쌍의 L1을 가중치 0.25로 더했습니다(축척 혼합 학습).
- **분해**: 120에폭 뒤 합성곱을 분해(rank 32 SVD, rank 384 CP)하고 30에폭을 더 학습합니다.

파라미터는 187만 개이고, 256 × 256 입력에서 39.1 GMAC입니다. QB, GF2, WV3 가중치를 센서별 3시드씩 공개합니다.
SSA-MRN 코드는 이 저장소에 복사하지 않았습니다. 저자 저장소를 git 하위 모듈 `third_party/SSA-MRN`(커밋 `a4ca40e` 고정)로 불러옵니다.

<a id="usage"></a>

## 사용법

```bash
git clone --recursive https://github.com/BIYONGHIYON/SMOC.git && cd SMOC
pip install -r requirements.txt
python scripts/download_weights.py                     # 가중치 9개, SHA-256 확인
```

데이터: [PanCollection](https://github.com/liangjiandeng/PanCollection)을 원래 폴더 구조(`QuickBird/`, `Gaofen 2/`, `WorldView 3/`, `WorldView 2/`) 그대로 둡니다.

```bash
python scripts/evaluate.py --data-root <data-root> --sensor QB                 # 학습 센서 (사영)
python scripts/evaluate.py --data-root <data-root> --sensor WV3 --target WV2   # 처음 보는 센서 (밴드 비율 보정 + 사영)
python scripts/evaluate.py ... --no-calibration --no-projection                # 보정 없이
python scripts/train.py --data-root <data-root> --sensor QB --seed 42 --work runs/QB_s42
```

참고:
- 공개 가중치는 프로젝트 저장소 [CtrS](https://github.com/BIYONGHIYON/CtrS)(실험 90, 같은 파일이 CtrS 릴리스 `weights-final`에도 있음)의 최종 체크포인트입니다. 이 코드는 그 출력을 비트 단위로 똑같이 재현합니다([`tools/verify_against_ctrs.py`](tools/verify_against_ctrs.py)).
- `train.py`는 학습 절차를 다시 구현한 것이며, 아직 끝까지 실행해 보지는 않았습니다.

모델 A·B 가중치는 [CtrS 표 3 릴리스](https://github.com/BIYONGHIYON/CtrS/releases/tag/rsl-table3-weights-v1)에 있습니다. 공개 비교 모델 5개의 장면별 지표와 평가 코드는 [실험 92 기록](https://github.com/BIYONGHIYON/CtrS/tree/c03a1b325b1140c635b0a2b21caedc965c8e32a8/SSA-MRN/experiments/performance/92_cross_model_calibration_projection)에 있습니다.

<a id="citation"></a>

## 인용

논문은 *Remote Sensing Letters*에 투고했으며 아직 게재되지 않았습니다. 게재되면 인용 정보를 여기에 추가합니다. 그전까지는 Zenodo에 보관한 코드([10.5281/zenodo.25018429](https://doi.org/10.5281/zenodo.25018429))를 인용해 주시고, SSA-MRN과 PanCollection도 함께 인용해 주세요.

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

## 라이선스

- 코드와 공개 가중치는 [MIT 라이선스](LICENSE)를 따릅니다.
- SSA-MRN 하위 모듈(`third_party/SSA-MRN`)에는 적용되지 않습니다. 원저자의 코드로, 이용 조건은 원저자가 정하며 원 저장소에는 라이선스 파일이 없습니다.
- PanCollection 데이터는 재배포하지 않습니다.
- 비교한 모델 5개는 이 저장소에 들어 있지 않습니다.

---

[English](README.md) | **한국어**
