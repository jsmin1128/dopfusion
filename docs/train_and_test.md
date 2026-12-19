# Training and testing

Prepare the data and the pretrained weights first ([data.md](data.md)), and for the VoD configs of
DopFusion also the motion labels ([motion_labels/](../motion_labels)). All commands run from the
repository root.

## Train

```bash
python tools/train.py configs/dopfusion/dopfusion_vod.py --work-dir work_dirs/dopfusion_vod_run1 \
    --cfg-options randomness.seed=1
```

Training runs for 40 epochs on one GPU and saves `epoch_N.pth` in the work folder (`--work-dir`).
The paper uses the runs below; [reproduce/](../reproduce) expects these folder names under
`work_dirs/`.

| Work folder | Config | `randomness.seed` |
|---|---|---|
| `dopfusion_vod_run1`, `_run2`, `_run3` | `configs/dopfusion/dopfusion_vod.py` | 1, 2, 3 |
| `mssf_pp_vod_run1`, `_run2`, `_run3` | `configs/mssf_pp/mssf_pp_vod.py` | not set, 1, 2 |
| `ablation/without_motion_compensation` | `configs/dopfusion/ablation/without_motion_compensation.py` | 1 |
| `ablation/without_grid_attention` | `configs/dopfusion/ablation/without_grid_attention.py` | 1 |
| `ablation/without_physical_prior` | `configs/dopfusion/ablation/without_physical_prior.py` | 1 |
| `ablation/without_stage2_doppler` | `configs/dopfusion/ablation/without_stage2_doppler.py` | 1 |
| `ablation/without_motion_scorer` | `configs/dopfusion/ablation/without_motion_scorer.py` | 1 |
| `ablation/uniform_assignment` | `configs/dopfusion/ablation/uniform_assignment.py` | 1 |
| `dopfusion_vod_single_scan` | `configs/dopfusion/dopfusion_vod_single_scan.py` | 1 |
| `mssf_pp_vod_single_scan` | `configs/mssf_pp/mssf_pp_vod_single_scan.py` | 1 |
| `dopfusion_tj4d` | `configs/dopfusion/dopfusion_tj4d.py` | 1 |
| `dopfusion_tj4d_raw_doppler_zeroed` | `configs/dopfusion/dopfusion_tj4d_raw_doppler_zeroed.py` | 1 |
| `mssf_pp_tj4d_5ch` | `configs/mssf_pp/mssf_pp_tj4d_5ch.py` | 1 |
| `mssf_pp_tj4d_7ch` | `configs/mssf_pp/mssf_pp_tj4d_7ch.py` | 1 |

The VoD configs of DopFusion read the motion labels in `data/vod_motion_labels` for the losses of
the motion-state head and the residual velocity head (Section III-C); the TJ4DRadSet configs do not
use motion labels. GPU training is not deterministic, so a retrained run differs from the paper's
run with the same seed.

## Test

```bash
python tools/test.py configs/dopfusion/dopfusion_vod.py \
    --checkpoint work_dirs/dopfusion_vod_run1/epoch_40.pth --work-dir work_dirs/test
```

`tools/test.py` scores the predictions with the official evaluation code of the dataset and
prints the AP of each class, for the entire annotated area and the driving corridor on VoD and for
each difficulty level on TJ4DRadSet. On VoD each DopFusion detection also carries a radial
velocity (`velocities`) and a motion-state score (`moving_scores`). Add
`--output_detsample_dir DIR` to save the detections. The motion-state results of the paper come
from the head refitted after training (Table 5, [evaluation/](../evaluation)), so they differ from
`moving_scores`.

The paper also averages over the band of epochs 32 to 40 of each run, scored with the tools in
[evaluation/](../evaluation):

```bash
python evaluation/predict_checkpoints.py configs/dopfusion/dopfusion_vod.py work_dirs/dopfusion_vod_run1
python evaluation/official_ap.py vod work_dirs/dopfusion_vod_run1/predictions
```

[reproduce/](../reproduce) turns the predictions of all runs into the tables of the paper.
