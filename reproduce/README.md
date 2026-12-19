# Reproducing the tables of the paper

Each script prints one table of the paper, or the numbers of one analysis in the text, computed
from your own training runs. Train the runs as described in
[docs/train_and_test.md](../docs/train_and_test.md), then save the detections of the band of
epochs 32 to 40 of every run:

```bash
python evaluation/predict_checkpoints.py CONFIG work_dirs/RUN
```

## Runs

The scripts expect the run folders below under `work_dirs/` (change the root with `--work-dirs`;
`refine_iou.py` takes `--checkpoint` instead) and are run from the repository root.

| Run folder | Config | `randomness.seed` |
|---|---|---|
| `dopfusion_vod_run1`, `_run2`, `_run3` | `configs/dopfusion/dopfusion_vod.py` | 1, 2, 3 |
| `mssf_pp_vod_run1`, `_run2`, `_run3` | `configs/mssf_pp/mssf_pp_vod.py` | not set, 1, 2 |
| `ablation/<name>`, one per config in `configs/dopfusion/ablation/` | `configs/dopfusion/ablation/<name>.py` | 1 |
| `dopfusion_vod_single_scan` | `configs/dopfusion/dopfusion_vod_single_scan.py` | 1 |
| `mssf_pp_vod_single_scan` | `configs/mssf_pp/mssf_pp_vod_single_scan.py` | 1 |
| `dopfusion_tj4d` | `configs/dopfusion/dopfusion_tj4d.py` | 1 |
| `dopfusion_tj4d_raw_doppler_zeroed` | `configs/dopfusion/dopfusion_tj4d_raw_doppler_zeroed.py` | 1 |
| `mssf_pp_tj4d_5ch` | `configs/mssf_pp/mssf_pp_tj4d_5ch.py` | 1 |
| `mssf_pp_tj4d_7ch` | `configs/mssf_pp/mssf_pp_tj4d_7ch.py` | 1 |
| `mssf_pp_tj4d_released` | `configs/mssf_pp/mssf_pp_tj4d_5ch.py` with the released MSSF-PP weights | no training |

## Scripts

| Script | Paper | Needs |
|---|---|---|
| `table1.py` | Table 1, Section IV-B1 | VoD runs of both models; `--fps` also times the models on the GPU |
| `table2.py` | Table 2 | VoD runs of both models |
| `table3.py` | Table 3, Section IV-B2 | TJ4DRadSet runs and the released weights |
| `table4.py` | Table 4, Section IV-D | VoD runs of both models, motion labels |
| `table5.py` | Table 5, Section IV-E | refinement features of the reported checkpoint, baseline predictions, motion labels |
| `table6.py` | Table 6, Section IV-F | VoD runs of both models and the ablation runs, motion labels |
| `table7.py` | Table 7, Fig. 4, Section IV-G | VoD runs of both models and the single-scan runs, motion labels |
| `refine_iou.py` | Section IV-C | reported checkpoint (`--checkpoint`, GPU) |
| `head_capacity.py` | Section IV-E | refinement features of the reported checkpoint, motion labels |
| `doppler_cell_frustum.py` | Section IV-F | ground truth from the matcher records of `dopfusion_vod_run1/predictions/epoch_40`, motion labels |
| `recall_no_radar_points.py` | Section V | predictions of the reported checkpoint and the baseline |

The reported checkpoint is the epoch of `dopfusion_vod_run1` with the highest EAA AP40 + DCA AP40
(Section IV-A). It is epoch 40 in the paper, and `table1.py` prints it for your runs. For
`table5.py` and `head_capacity.py`, save its features on both splits (replace 40 with your epoch):

```bash
for split in train val; do
  python evaluation/dump_stage2_features.py configs/dopfusion/dopfusion_vod.py \
      work_dirs/dopfusion_vod_run1/epoch_40.pth work_dirs/dopfusion_vod_run1/stage2_features --split $split
done
```

`refine_iou.py` loads `work_dirs/dopfusion_vod_run1/epoch_40.pth` by default. Pass the path of your
reported checkpoint with `--checkpoint`.

For `table3.py`, save the predictions of the released MSSF-PP weights for TJ4DRadSet
(`mssf_pp_tj4d/epoch_40.pth` in `MSSF_ckpt.zip`, see [docs/data.md](../docs/data.md)):

```bash
python evaluation/predict_checkpoints.py configs/mssf_pp/mssf_pp_tj4d_5ch.py \
    work_dirs/mssf_pp_tj4d_released --checkpoint /path/to/mssf_pp_tj4d/epoch_40.pth --epochs 40
```

## Differences from the paper

GPU computation is not deterministic, so retrained runs differ from those of the paper, and repeated
inference with one checkpoint can change scores in the last digits. The Moving AP of cars varies
most between runs, because the validation split contains few moving cars. The car Moving AP of a
single run can differ from the band mean in Table 4 of the paper (27 checkpoints of three seeds) by
more than the standard deviation given there.

The official evaluation in this repository computes rotated IoU as the VoD devkit does. The official
and strict AP in the paper were computed with an earlier implementation, so they can differ slightly
from what these scripts print.

In Section IV-F of the paper, the share of frustum returns outside the object was computed with each
frustum placed half a box height too low. `doppler_cell_frustum.py` places the frustum on the box,
so it prints a slightly lower share; the conclusion is the same.
