# DopFusion

DopFusion은 4D 레이더와 카메라를 쓰는 2단계 검출기로, 레이더가 점마다 재는 Doppler 속도를 이용합니다. 누적한
레이더 한 프레임만으로, 추적 없이 객체마다 3D 상자, 시선 방향 속도, 이동 여부(이동/정지)를 함께 냅니다.
[MSSF](https://github.com/EricLiuhhh/MSSF)와 [MMDetection3D](https://github.com/open-mmlab/mmdetection3d)를
바탕으로 만들었습니다.

이 저장소는 다음 논문의 코드입니다.

> J. Min and J. Lee, "DopFusion: Doppler-Aware 4-D Radar–Camera Fusion for Joint 3-D Object
> Detection, Radial Velocity, and Motion-State Estimation," *IEEE Access*, vol. 14,
> pp. 183403–183423, 2026. [doi:10.1109/ACCESS.2026.3756114](https://doi.org/10.1109/ACCESS.2026.3756114)

[English](README.md)

<p align="center"><img src="docs/images/demo.gif" alt="VoD 검증 분할의 한 구간에서 DopFusion이 낸 결과" width="830"></p>

VoD 검증 분할의 한 구간에서 DopFusion이 낸 결과입니다. 움직이는 객체는 주황색, 정지한 객체는 회색 상자로
그렸습니다. 카메라 영상에서는 상자마다 클래스를 적고, 상자 안에 레이더 점이 있는 움직이는 객체에는 시선 방향
속력도 적었습니다. 얼굴과 번호판은 흐리게 처리했습니다.

## 방법

![DopFusion 구조](docs/images/architecture.png)

1단계는 MSSF-PP에 모션 스코어러를 더한 것입니다. 스코어러는 레이더 점이 pillar 인코더에 들어가기 전에 점마다
Doppler로 이동 점수를 계산해 붙입니다. 스코어러가 학습하는 파라미터는 두 개입니다. 2단계는 후보마다 세 가지
입력을 함께 보고 상자를 다듬습니다. 세 입력은 후보에 속한 레이더 점(Doppler로 움직임을 보정한 것),
점유·Doppler·기하 통계 벡터, 격자 교차 어텐션으로 뽑은 이미지·BEV 특징입니다. 시선 방향 속도는 점의
Doppler에서 닫힌 형식으로 바로 계산합니다. 이동 여부는 Doppler 크기의 90번째 백분위수를 기준(앵커)으로 삼는
작은 헤드가 판정합니다. 그림은 논문의 그림 1입니다(CC BY 4.0).

## 결과

숫자는 논문에서 가져왔습니다. 앞의 두 표에서 MSSF 행은 MSSF가 발표한 값입니다.

VoD 검증 분할, AP11(%), 전체 주석 영역(EAA)과 주행 회랑 영역(DCA):

| 방법 | EAA Car | EAA Ped. | EAA Cyc. | EAA mAP | DCA Car | DCA Ped. | DCA Cyc. | DCA mAP |
|---|---|---|---|---|---|---|---|---|
| MSSF-V | 52.53 | 51.58 | 75.77 | 59.96 | 89.08 | 66.78 | 88.10 | 81.32 |
| MSSF-PP | 60.96 | 51.28 | 77.69 | 63.31 | 90.60 | 60.39 | 88.35 | 79.78 |
| DopFusion | 61.59 | 51.85 | 76.73 | 63.39 | 90.70 | 61.46 | 94.88 | 82.35 |

세 시드의 32~40 에폭 평균 AP40으로 보면, DopFusion은 같은 방식으로 학습·평가한 MSSF-PP 재현 모델보다 공식
IoU 문턱에서 1.5/0.9(EAA/DCA), 더 엄격한 문턱에서 5.3/5.3 앞섭니다. 공식 문턱은 차량 0.5, 보행자·자전거
0.25이고, 엄격한 문턱은 차량 0.7, 보행자·자전거 0.5입니다.

TJ4DRadSet 시험 분할, 70 m 이내 객체의 AP40(%, moderate 수준). 클래스 열은 3D AP입니다.

| 방법 | Car | Ped. | Cyc. | Truck | 3D mAP | BEV mAP |
|---|---|---|---|---|---|---|
| MSSF-V | 45.18 | 33.61 | 55.88 | 17.20 | 37.97 | 43.11 |
| MSSF-PP | 52.04 | 35.11 | 55.72 | 24.14 | 41.75 | 48.41 |
| DopFusion | 56.07 | 35.50 | 57.18 | 24.17 | 43.23 | 50.01 |

VoD 검증 분할의 전체 주석 영역에서 잰 Moving AP(%)입니다. 움직이는 객체만으로 계산한 AP이고 정지한 객체와
이동 여부 라벨이 없는 객체는 채점에서 뺍니다. MSSF는 이 지표를 발표하지 않았으므로 MSSF-PP 행은 저희가
재현한 모델의 값입니다. "논문 보고"는 첫 표의 DopFusion 체크포인트이고, "27개 평균"은 세 시드의 32~40 에폭
체크포인트 27개를 평균한 값입니다.

| 방법 | 체크포인트 | AP11 | AP40 |
|---|---|---|---|
| MSSF-PP | 마지막 에폭 | 57.54 | 57.52 |
| DopFusion | 논문 보고 | 63.80 | 62.88 |
| MSSF-PP | 27개 평균 | 58.71 | 58.27 |
| DopFusion | 27개 평균 | 63.07 | 62.47 |

VoD에서 1 m/s 이상으로 움직이는 객체를 올바르게 검출했을 때 시선 방향 속도의 속력 오차는 0.41 m/s입니다. 이
오차는 학습 분할의 클래스별 평균 속력을 그대로 예측하는 방법보다 41% 낮습니다. Doppler가 재는 시선 방향
성분의 오차는 0.17 m/s이고, 접선 방향 성분은 구하지 못합니다. 이동 여부 판정의 클래스 내 AUC는 차량과 보행자
평균 0.980입니다. Doppler 크기의 90번째 백분위수 하나만 쓰면 0.975이고, 이 기준을 뺀 이동 여부 헤드는
0.615입니다.

2단계를 더하면 파라미터가 0.19M개, 프레임당 시간이 8.8 ms 늘어납니다. 전체 모델은 RTX 3090에서 14.2 FPS로
동작합니다.

## 시작하기

1. 환경 설치: [docs/install.md](docs/install.md)
2. VoD·TJ4DRadSet과 이미지 백본 사전학습 가중치 준비: [docs/data.md](docs/data.md)
3. VoD 이동 라벨 만들기: [motion_labels/](motion_labels)
4. 학습과 평가: [docs/train_and_test.md](docs/train_and_test.md)
5. 논문 표 재현: [reproduce/](reproduce)

학습한 DopFusion 가중치는 제공하지 않습니다. 아래 명령은 VoD에서 모델을 학습하고 마지막 체크포인트를
평가합니다.

```bash
python tools/train.py configs/dopfusion/dopfusion_vod.py --work-dir work_dirs/dopfusion_vod_run1 \
    --cfg-options randomness.seed=1
python tools/test.py configs/dopfusion/dopfusion_vod.py \
    --checkpoint work_dirs/dopfusion_vod_run1/epoch_40.pth --work-dir work_dirs/test
```

DopFusion 코드와 문서는 다음 폴더에 있습니다.

```
configs/dopfusion/          DopFusion 설정. ablation/ 에 IV-F절의 변형
configs/mssf_pp/            베이스라인 MSSF-PP 설정
mmdet3d/models/dopfusion/   모델과 이동 라벨 읽기
tools/dataset_converters/   TJ4DRadSet 변환 (prepare_tj4d.py, convert_tj4d_7ch.py)
motion_labels/              VoD 주석에서 속도·이동 라벨을 만드는 스크립트
evaluation/                 체크포인트별 AP, 엄격 IoU AP, Moving AP, 속도·이동 여부, 실행 시간
reproduce/                  논문 표마다 스크립트 하나
docs/                       설치, 데이터, 학습과 평가 안내
```

나머지는 MSSF와 MMDetection3D에서 온 코드입니다. [README_MSSF.md](README_MSSF.md)는 MSSF의 원래
README입니다. 그 안의 설치·데이터 명령은 이 저장소에는 맞지 않습니다.

## 인용

```bibtex
@article{min2026dopfusion,
  author  = {Min, Jongseok and Lee, Jinho},
  title   = {{DopFusion}: {Doppler}-Aware {4-D} Radar--Camera Fusion for Joint {3-D} Object Detection, Radial Velocity, and Motion-State Estimation},
  journal = {IEEE Access},
  year    = {2026},
  volume  = {14},
  pages   = {183403--183423},
  doi     = {10.1109/ACCESS.2026.3756114}
}
```

## 감사의 글

이 저장소의 연구에는 [View-of-Delft(VoD) 데이터셋](https://github.com/tudelft-iv/view-of-delft-dataset)을
사용했습니다. [TJ4DRadSet](https://github.com/TJRadarLab/TJ4DRadSet)도 사용했습니다. 코드는
[MSSF](https://github.com/EricLiuhhh/MSSF)와 [MMDetection3D](https://github.com/open-mmlab/mmdetection3d)를
바탕으로 합니다. 데이터와 코드를 공개해 준 저자들께 감사드립니다. 이 저장소를 사용한다면 다음 논문도
인용해 주십시오.

```bibtex
@article{liu2025mssf,
  author  = {Liu, Hongsi and Liu, Jun and Jiang, Guangfeng and Jin, Xin},
  title   = {{MSSF}: A {4D} Radar and Camera Fusion Framework With Multi-Stage Sampling for {3D} Object Detection in Autonomous Driving},
  journal = {IEEE Transactions on Intelligent Transportation Systems},
  year    = {2025},
  volume  = {26},
  number  = {6},
  pages   = {8641--8656},
  doi     = {10.1109/TITS.2025.3554313}
}

@article{palffy2022vod,
  author  = {Palffy, Andras and Pool, Ewoud and Baratam, Srimannarayana and Kooij, Julian F. P. and Gavrila, Dariu M.},
  title   = {Multi-Class Road User Detection With 3+1{D} Radar in the {View-of-Delft} Dataset},
  journal = {IEEE Robotics and Automation Letters},
  year    = {2022},
  volume  = {7},
  number  = {2},
  pages   = {4961--4968},
  doi     = {10.1109/LRA.2022.3147324}
}

@inproceedings{zheng2022tj4dradset,
  author    = {Zheng, Lianqing and Ma, Zhixiong and Zhu, Xichan and Tan, Bin and Li, Sen and Long, Kai and Sun, Weiqi and Chen, Sihan and Zhang, Lu and Wan, Mengyue and Huang, Libo and Bai, Jie},
  title     = {{TJ4DRadSet}: A {4D} Radar Dataset for Autonomous Driving},
  booktitle = {Proceedings of the IEEE 25th International Conference on Intelligent Transportation Systems (ITSC)},
  year      = {2022},
  pages     = {493--498},
  doi       = {10.1109/ITSC55140.2022.9922539}
}
```

This work was supported by Korea Institute for Advancement of Technology (KIAT) grant funded by Korean Government (MOTIE), HRD Program for Industrial Innovation under Grant RS-2024-00415938.

## 라이선스

DopFusion이 더한 코드는 [Apache License 2.0](LICENSE)으로 공개합니다. 이 저장소는 MSSF를 포크한 것이고,
MSSF 코드는 [MSSF Custom License v1.0](LICENSE_MSSF)을 따릅니다. 이 라이선스는 학술 이용과 상업적 이용을 모두
무료로 허용하지만, 영리 조직은 처음 사용한 날부터 30일 안에 MSSF 연락처로 이메일을 보내 알려야 합니다(10조).
OSI 승인 라이선스가 아니므로 저장소 전체가 Apache License인 것은 아닙니다. MSSF의 바탕인 MMDetection3D
코드에는 Apache License 2.0이 그대로 적용됩니다. KITTI 평가, 회전 IoU, Lovasz loss 코드의 라이선스는
[LICENSE_THIRD_PARTY](LICENSE_THIRD_PARTY)에 있습니다. DopFusion이 더하거나 바꾼 것은 [NOTICE](NOTICE)에
적었습니다. 구조 그림은 논문의 그림 1이며 CC BY 4.0으로 게재되었습니다. 데이터셋은 이 저장소에 들어 있지
않으며 각 데이터셋의 라이선스를 따릅니다.
