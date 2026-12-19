# DopFusion

DopFusion is a two-stage 4D radar-camera detector. For each object it outputs a 3D box, a radial
velocity, and a motion state (moving or static), from a single accumulated radar frame and without
tracking. It is built on [MSSF](https://github.com/EricLiuhhh/MSSF) and
[MMDetection3D](https://github.com/open-mmlab/mmdetection3d).

This repository contains the code of the paper:

> J. Min and J. Lee, "DopFusion: Doppler-Aware 4-D Radar–Camera Fusion for Joint 3-D Object
> Detection, Radial Velocity, and Motion-State Estimation," *IEEE Access*, vol. 14,
> pp. 183403–183423, 2026. [doi:10.1109/ACCESS.2026.3756114](https://doi.org/10.1109/ACCESS.2026.3756114)

[한국어](README_ko.md)

<p align="center"><img src="docs/images/demo.gif" alt="DopFusion on a VoD validation clip" width="830"></p>

DopFusion on a clip of the VoD validation set. Boxes are orange for moving objects and gray for
static ones. A moving object with radar points in its box is labeled with its radial speed, every
other box with its class. Faces and license plates are blurred.

## Method

![DopFusion architecture](docs/images/architecture.png)

The first stage is MSSF-PP with a motion scorer that adds a learned motion score to every radar
point before the pillar encoder. The second stage refines each proposal from three inputs: the radar
points of the proposal, motion-compensated with their Doppler; a vector of occupancy, Doppler, and
geometry statistics; and image and BEV features sampled by grid cross-attention. The radial velocity
is read out from the Doppler of the points in closed form, and the motion state comes from a small
head anchored on the 90th-percentile Doppler magnitude. The figure is Fig. 1 of the paper
(CC BY 4.0).

## Results

The numbers are those of the paper. In the first two tables, the MSSF rows are the values published
by MSSF.

VoD validation set, AP11 (%) over the entire annotated area (EAA) and the driving corridor area
(DCA):

| Method | EAA Car | EAA Ped. | EAA Cyc. | EAA mAP | DCA Car | DCA Ped. | DCA Cyc. | DCA mAP |
|---|---|---|---|---|---|---|---|---|
| MSSF-V | 52.53 | 51.58 | 75.77 | 59.96 | 89.08 | 66.78 | 88.10 | 81.32 |
| MSSF-PP | 60.96 | 51.28 | 77.69 | 63.31 | 90.60 | 60.39 | 88.35 | 79.78 |
| DopFusion | 61.59 | 51.85 | 76.73 | 63.39 | 90.70 | 61.46 | 94.88 | 82.35 |

TJ4DRadSet test split, AP40 (%) for objects within 70 m (moderate level). The class columns are
3D AP:

| Method | Car | Ped. | Cyc. | Truck | 3D mAP | BEV mAP |
|---|---|---|---|---|---|---|
| MSSF-V | 45.18 | 33.61 | 55.88 | 17.20 | 37.97 | 43.11 |
| MSSF-PP | 52.04 | 35.11 | 55.72 | 24.14 | 41.75 | 48.41 |
| DopFusion | 56.07 | 35.50 | 57.18 | 24.17 | 43.23 | 50.01 |

Moving AP on the VoD validation set (%), over the entire annotated area: the AP over moving
objects, with static objects and objects without a motion label as don't-care. MSSF does not
report this metric, so the MSSF-PP rows are our reproduction. "Reported" is the DopFusion
checkpoint of the first table, and the mean is over epochs 32 to 40 of three seeds.

| Method | Checkpoints | AP11 | AP40 |
|---|---|---|---|
| MSSF-PP | final epoch | 57.54 | 57.52 |
| DopFusion | reported | 63.80 | 62.88 |
| MSSF-PP | mean of 27 | 58.71 | 58.27 |
| DopFusion | mean of 27 | 63.07 | 62.47 |

On VoD, the radial velocity has a speed error of 0.41 m/s on objects moving at 1 m/s or more, and
the motion state separates moving from static cars and pedestrians with a within-class AUC of
0.980.

## Getting started

1. Install the environment: [docs/install.md](docs/install.md)
2. Prepare VoD, TJ4DRadSet, and the pretrained weights: [docs/data.md](docs/data.md)
3. Generate the VoD motion labels: [motion_labels/](motion_labels)
4. Train and test: [docs/train_and_test.md](docs/train_and_test.md)
5. Reproduce the tables of the paper: [reproduce/](reproduce)

```bash
python tools/train.py configs/dopfusion/dopfusion_vod.py --work-dir work_dirs/dopfusion_vod_run1 \
    --cfg-options randomness.seed=1
python tools/test.py configs/dopfusion/dopfusion_vod.py \
    --checkpoint work_dirs/dopfusion_vod_run1/epoch_40.pth --work-dir work_dirs/test
```

The DopFusion code is in these folders:

```
configs/dopfusion/          DopFusion configs; ablation/ holds the variants of Section IV-F
configs/mssf_pp/            MSSF-PP baseline configs
mmdet3d/models/dopfusion/   model
tools/dataset_converters/   prepare_tj4d.py and convert_tj4d_7ch.py for TJ4DRadSet
motion_labels/              scripts that derive velocity and motion labels from the VoD annotations
evaluation/                 strict-IoU AP, Moving AP, velocity and motion state
reproduce/                  one script per table of the paper
docs/                       installation, data, training and testing
```

The rest comes from MSSF and MMDetection3D. [README_MSSF.md](README_MSSF.md) is the original MSSF
README.

## Citation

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

## Acknowledgments

The research in this repository was conducted using the
[View-of-Delft (VoD) dataset](https://github.com/tudelft-iv/view-of-delft-dataset). We also use
[TJ4DRadSet](https://github.com/TJRadarLab/TJ4DRadSet). The code is built on
[MSSF](https://github.com/EricLiuhhh/MSSF) and
[MMDetection3D](https://github.com/open-mmlab/mmdetection3d). We thank their authors for releasing
the data and the code. If you use this repository, please also cite:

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

## License

The code added by DopFusion is released under the [Apache License 2.0](LICENSE). This repository
is a fork of MSSF, which builds on MMDetection3D (Apache License 2.0). MSSF has no license yet.
The owner of the MSSF repository supports releasing this code together with MSSF, with
attribution, while the MSSF license is under review ([issue comment](https://github.com/EricLiuhhh/MSSF/issues/5#issuecomment-7159588667)).
The MSSF code in this repository will follow that license once it is published.
[NOTICE](NOTICE) lists what DopFusion adds and changes. The architecture figure is Fig. 1 of the
paper, published under CC BY 4.0. The datasets are not part of this repository and keep their own
licenses.
