# 3D Shape Reconstruction based on Frequency-Aware Local Feature Enhancement

**주파수 인지 지역 특징 강화 기반 3D 형상 복원**

ASK 2026 학술발표대회 · 논문집 33권 1호, pp. 467–470  
설재훈, 장한결, 최승범, 김경민, 이규원, 김영균

[Paper](https://kiss.kstudy.com/Detail/Ar?key=4254299)

## Overview

단일 RGB 이미지로부터 보이지 않는 영역을 포함한 물체의 3차원 형상을 복원하는 연구이다.

기존 MLP 기반 형상 복원 모델은 저주파 성분을 우선적으로 학습하는 **Spectral Bias** 특성으로 인해 모서리, 표면 굴곡, 구조 내부의 빈 공간 등 세부 기하 정보를 과도하게 평활화하는 경향이 있다. 이를 개선하기 위해 이산 웨이블릿 변환(DWT)으로 추출한 주파수 특징을 이용하여 지역 특징을 선택적으로 강화하고, 전역 형상과 국소 디테일을 독립적으로 예측하는 이중 디코더 구조를 제안한다.

정밀한 물체 형상 정보가 필요한 로봇 파지 및 조작 계획에 활용할 수 있는 3D 형상 복원을 목표로 한다.

## Method

### Network Architecture

<p align="center">
  <a href="Image_Data/README/system-architecture.png"><img src="Image_Data/README/system-architecture.png" width="760" alt="Overall network architecture"></a><br>
  <sub>Overall system architecture</sub>
</p>

전체 네트워크는 **Spatial & Frequency Feature Extraction**과 **Double-Track Decoder**로 구성된다. 입력 이미지에서 추출한 전역·지역·주파수 특징을 기반으로 임의의 3D 좌표에 대한 점유 확률을 예측하고, 연속적인 점유 함수로부터 3D 메쉬를 생성한다.

### Spatial & Frequency Feature Extraction

<p align="center">
  <a href="Image_Data/README/feature-extraction.png"><img src="Image_Data/README/feature-extraction.png" width="680" alt="Spatial and frequency feature extraction"></a><br>
  <sub>Spatial branch and frequency branch</sub>
</p>

**Spatial Branch**

- ResNet-18을 인코더 백본으로 사용하여 이미지의 계층적 공간 특징을 추출한다.
- Global Average Pooling을 통해 256차원 전역 특징을 생성하고, 네 개의 ResNet 계층에서 다중 스케일 지역 특징을 함께 수집한다.
- 3D 질의 좌표를 카메라 파라미터로 이미지 평면에 투영한 뒤, 각 특징 맵에서 bilinear sampling을 수행하여 해당 위치의 960차원 지역 특징을 구성한다.

**Frequency Branch**

- 2단계 Haar DWT를 적용하여 입력 이미지를 LL, LH, HL, HH 주파수 대역으로 분해한다.
- 각 단계의 고주파 성분(LH, HL, HH)을 결합한다. 첫 번째 단계의 LL 성분은 다음 단계의 DWT 입력으로 활용한다.
- 서로 다른 해상도의 고주파 맵을 결합한 뒤 합성곱 및 잔차 블록을 통해 144채널 주파수 특징 맵으로 정제한다.

$$
F_{\mathrm{HF}} = \mathrm{Concat}(X_{\mathrm{LH}}, X_{\mathrm{HL}}, X_{\mathrm{HH}})
$$

### Double-Track Decoder

<p align="center">
  <a href="Image_Data/README/double-track-decoder.png"><img src="Image_Data/README/double-track-decoder.png" width="740" alt="Global decoder, local decoder and attention gate"></a><br>
  <sub>Double-track decoder and frequency-aware attention gate</sub>
</p>

**Global Decoder**

3D 질의 좌표와 전역 특징을 이용하여 물체의 전체적인 형상을 나타내는 logit을 예측한다. 5개의 잔차 블록에 Conditional Batch Normalization(CBN)을 적용하여 전역 이미지 특징을 3D 좌표의 표현에 반영한다.

**Local Decoder**

3D 좌표가 투영된 위치의 주파수 특징, 전역 특징 및 카메라 좌표계의 깊이 정보를 결합하여 포인트별 가중치를 산출한다. 이 가중치를 지역 특징에 적용하여 복원에 유의미한 세부 정보를 선택적으로 강화한다.

$$
\alpha = 2\sigma\left(\mathrm{MLP}([f_{\mathrm{freq}},c,z])\right)
$$

$$
\hat{f}_{\mathrm{local}} = \alpha \odot f_{\mathrm{local}}
$$

강화된 지역 특징에 3D 좌표의 임베딩과 전역 특징을 결합하고, Batch Normalization을 적용하지 않은 4개의 잔차 블록을 통과시켜 국소 기하 구조를 보완하는 logit을 생성한다.

### Implicit Occupancy & Mesh Reconstruction

전역 형상과 지역 디테일을 각각 예측한 두 디코더의 logit을 합산한 후 sigmoid 함수를 적용하여 3D 좌표 $p$의 최종 점유 확률을 산출한다.

$$
O(p) = \sigma\left(L_{\mathrm{global}}(p)+L_{\mathrm{local}}(p)\right)
$$

추론 시 3D 격자에 대한 점유 확률 볼륨을 생성하고, 결정 경계 및 Marching Cubes 알고리즘을 적용하여 최종 3D 메쉬를 복원한다.

## Experiments

### Dataset

[ShapeNet Core](https://shapenet.org/) 데이터셋에 [Occupancy Networks](https://github.com/autonomousvision/occupancy_networks)의 전처리 프로토콜을 적용하였다. 각 3D 객체에 대해 24개 시점의 RGB 이미지와 카메라 파라미터, 3D 질의 좌표 및 이진 점유 레이블을 사용한다.

<div align="center">

| Train | Validation | Test |
| :---: | :---: | :---: |
| 35,024 | 4,378 | 4,381 |

<sub>기존 데이터 분할 기록 기준.</sub>

</div>

### Evaluation Protocol

단일 전역 특징 기반의 Occupancy Network를 Baseline으로 설정하여 제안 모델과 비교하였다.

- **Volumetric IoU**: 예측 점유 영역과 정답 점유 영역의 일치도
- **Chamfer Distance (CD)**: 예측 표면과 정답 표면의 양방향 최근접 거리
- **F-score (F1)**: 정규화 좌표의 0.01 거리 기준 표면점 정밀도와 재현율의 조화평균

## Results

### Qualitative Results

<p align="center">
  <a href="Image_Data/README/qualitative-results.png"><img src="Image_Data/README/qualitative-results.png" width="760" alt="Input image, baseline, proposed reconstruction and ground truth comparisons"></a><br>
  <sub>Input image · Baseline · Ours · Ground truth</sub>
</p>

기존 Baseline은 물체의 전반적인 형상을 복원하지만, 벤치 등받이와 의자 다리 사이의 빈 공간 등 복잡한 기하 구조에서 과도한 평활화가 나타난다. 제안 모델은 주파수 기반 지역 특징을 활용하여 이러한 구조와 세부 표면 형상을 보다 정교하게 복원한다.

### Quantitative Results

<div align="center">

| Method | IoU ↑ (%) | CD ↓ | F1 ↑ (%) |
| :--- | :---: | :---: | :---: |
| Baseline | 58.97 | 0.0192 | 50.93 |
| **Ours** | **60.10** | **0.0161** | **55.83** |

</div>

논문 표 1의 전체 클래스 평균에서 IoU는 **1.13%p**, F1은 **4.90%p** 향상되었으며, CD는 13개 클래스 모두에서 감소하였다. 논문에서 보고한 평균 CD 감소율은 **16.32%**이다(표의 반올림된 수치 기준 약 16.15%).

<details>
<summary>Category-wise results (13 categories)</summary>

| Category | Baseline IoU ↑ (%) | Ours IoU ↑ (%) | Baseline CD ↓ | Ours CD ↓ | Baseline F1 ↑ (%) | Ours F1 ↑ (%) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| Plane | **58.30** | 56.70 | 0.0151 | **0.0125** | 61.35 | **62.73** |
| Bench | 48.25 | **50.27** | 0.0173 | **0.0136** | 55.03 | **59.89** |
| Table | 53.18 | **55.31** | 0.0182 | **0.0154** | 57.27 | **62.88** |
| Car | 73.78 | **74.53** | 0.0157 | **0.0133** | 53.94 | **61.10** |
| Chair | 53.34 | **55.66** | 0.0205 | **0.0179** | 41.78 | **47.65** |
| Gun | **47.39** | 47.08 | 0.0151 | **0.0136** | **54.42** | 52.81 |
| Lamp | 39.29 | **42.37** | 0.0403 | **0.0247** | 37.26 | **45.16** |
| Sofa | 69.30 | **70.46** | 0.0186 | **0.0159** | 48.09 | **52.71** |
| Speaker | **67.28** | 65.95 | 0.0273 | **0.0253** | 39.99 | **41.56** |
| Boat | 54.73 | **56.54** | 0.0203 | **0.0181** | 40.29 | **45.49** |
| Cabinet | **74.50** | 73.67 | 0.0162 | **0.0155** | 57.46 | **60.44** |
| Phone | 73.19 | **74.48** | 0.0150 | **0.0130** | 60.94 | **68.78** |
| Display | 53.52 | **54.49** | 0.0236 | **0.0217** | 37.94 | **41.79** |
| Mean | 58.97 | **60.10** | 0.0192 | **0.0161** | 50.93 | **55.83** |

</details>

### Discussion

실험 결과, 주파수 기반 지역 특징 강화와 이중 디코더 구조가 기존 전역 특징 기반 복원 모델의 세부 형상 표현을 개선함을 확인하였다. 이러한 형상 정보는 향후 로봇의 파지점 및 접촉면 추정, 충돌을 고려한 파지 경로 계획에 활용할 수 있다.

<details>
<summary>Depth ambiguity and future direction</summary>

<p align="center">
  <a href="Image_Data/README/depth-ambiguity.png"><img src="Image_Data/README/depth-ambiguity.png" width="530" alt="Reconstructed bench viewed from different angles"></a><br>
  <sub>Single-view reconstruction and depth ambiguity</sub>
</p>

단일 시점 복원에서 발생하는 깊이 모호성을 완화하기 위한 후속 연구 방향으로, 객체의 특징을 여러 직교 평면에 투영하여 통합하는 Multi-Plane 표현을 고려하였다.

</details>

## Repository Structure

```text
ASK2026_3D-Shape-Reconstruction/
├── Baseline_Model/       # 전역 특징 기반 Baseline 모델
├── Ours_Model/           # 주파수 인지 이중 디코더 모델
├── Sub_Module/           # 모델 구성 요소 및 DWT 구현 노트북
├── Image_Data/           # 네트워크 구조 및 실험 결과 이미지
│   └── README/           # README용 정돈된 이미지
├── Reference/            # 참고 문헌
└── README.md
```

[Baseline_Model](Baseline_Model/)과 [Ours_Model](Ours_Model/)은 데이터 처리, 모델, 손실 함수, 학습 및 추론 모듈을 포함한다. 제안 모델의 핵심 구현은 [Encoder.py](Ours_Model/model/Encoder.py), [Decoder.py](Ours_Model/model/Decoder.py), [Network.py](Ours_Model/model/Network.py)에 있으며, [Main.py](Ours_Model/Main.py) 및 [Test_Inference.py](Ours_Model/Test_Inference.py)에서 학습·평가 구조를 확인할 수 있다.

공개 학습 코드에는 기존 Occupancy Network의 가중치를 활용하여 주파수 분기와 Local Decoder를 우선 학습한 후 전체 모델을 미세 조정하는 단계적 학습 구조가 포함되어 있다.

## Publication & Citation

**Jaehun Seol**, Hangyul Jang, Seungbeom Choi, Gyeongmin Kim, Gyuwon Lee, Younggyun Kim. *3D Shape Reconstruction based on Frequency-Aware Local Feature Enhancement.* ASK 2026 학술발표대회 논문집, 33(1), 467–470, 2026. [Paper](https://kiss.kstudy.com/Detail/Ar?key=4254299)

```bibtex
@inproceedings{seol2026frequency,
  title     = {3D Shape Reconstruction based on Frequency-Aware Local Feature Enhancement},
  author    = {Seol, Jaehun and Jang, Hangyul and Choi, Seungbeom and Kim, Gyeongmin and Lee, Gyuwon and Kim, Younggyun},
  booktitle = {ASK 2026 학술발표대회 논문집},
  volume    = {33},
  number    = {1},
  pages     = {467--470},
  year      = {2026},
  url       = {https://kiss.kstudy.com/Detail/Ar?key=4254299}
}
```

## References

- [Full reference list](Reference/참고문헌)
