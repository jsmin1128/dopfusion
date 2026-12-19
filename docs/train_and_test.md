# Training and testing

Prepare the data and the pretrained weights first ([data.md](data.md)), and for the VoD configs of
DopFusion also the motion labels ([motion_labels/](../motion_labels)). All commands run from the
repository root.

## Train

```bash
python tools/train.py configs/dopfusion/dopfusion_vod.py --work-dir work_dirs/dopfusion_vod_run1 \
    --cfg-options randomness.seed=1
```

Training runs for 40 epochs on one GPU and saves `epoch_N.pth` in the work folder (`--work-dir`). A
DopFusion run on VoD takes about 10.5 hours on one RTX 3090, with a peak GPU memory of about 12.5 GB
in the training log. Each checkpoint is about 180 MB, so a run needs about 7 GB of disk space.
`tools/train.py` and `tools/test.py` set `CUDA_VISIBLE_DEVICES=0`, as in MSSF, so they run on the
first GPU.

The runs of the paper are listed with their work folders, configs and seeds in
[reproduce/README.md](../reproduce/README.md). The scripts in [reproduce/](../reproduce) expect
those folder names under `work_dirs/`.

The VoD configs of DopFusion read the motion labels in `data/vod_motion_labels` for the losses of
the motion-state head and the residual velocity head (Section III-C). The TJ4DRadSet configs do not
use motion labels. GPU training is not deterministic, so a retrained run differs from the paper's
run with the same seed.

## Test

```bash
python tools/test.py configs/dopfusion/dopfusion_vod.py \
    --checkpoint work_dirs/dopfusion_vod_run1/epoch_40.pth --work-dir work_dirs/test
```

`tools/test.py` scores the predictions with the official evaluation code of the dataset and prints
the AP of each class, for the entire annotated area and the driving corridor on VoD and for each
difficulty level on TJ4DRadSet. Each DopFusion detection also carries a radial velocity
(`velocities`) and a motion-state score (`moving_scores`). The radial velocity is a vector in the
x-y plane of the radar frame, along the line from the radar to the box center. It is zero when no
radar point lies within the box footprint scaled by 1.2. On TJ4DRadSet, which has no motion labels,
the motion-state head is not trained, so `moving_scores` there are not motion-state probabilities.
Add `--output_detsample_dir DIR` to save the detections. The motion-state results of the paper come
from the head refitted after training (Table 5, [evaluation/](../evaluation)), so they differ from
`moving_scores`.

The paper also averages over the band of epochs 32 to 40 of each run, scored with the tools in
[evaluation/](../evaluation):

```bash
python evaluation/predict_checkpoints.py configs/dopfusion/dopfusion_vod.py work_dirs/dopfusion_vod_run1
python evaluation/official_ap.py vod work_dirs/dopfusion_vod_run1/predictions
```

[reproduce/](../reproduce) turns the predictions of all runs into the tables of the paper.
