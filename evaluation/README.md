# Evaluation tools

These tools compute the results that `tools/test.py` does not: AP of saved detections over many
checkpoints (at the official and the stricter IoU thresholds), Moving AP, the velocity and
motion-state metrics, and the runtime. Run them from the repository root. The scripts in
[reproduce/](../reproduce) combine them into the tables of the paper.

| Tool | Input | Output |
|---|---|---|
| `predict_checkpoints.py` | config, run folder with `epoch_N.pth` | detections of each checkpoint (epochs 32 to 40 by default) on the validation split, `RUN_DIR/predictions/epoch_N/` |
| `official_ap.py` | `vod` or `tj4d`, `RUN_DIR/predictions` | VoD AP11 and AP40 (EAA, DCA) or TJ4DRadSet moderate AP40, per checkpoint and as the mean over the band (epochs 32 to 40 by default) |
| `strict_iou_ap.py` | `RUN_DIR/predictions` | VoD AP at the stricter IoU thresholds of Table 2 (cars 0.7, pedestrians and cyclists 0.5) |
| `match_detections.py` | prediction folders, motion labels | detections matched to the ground truth, with the derived motion labels attached |
| `moving_ap.py` | prediction folders, motion labels | Moving AP; with `--paired-with`, the paired block bootstrap of Section IV-D |
| `dump_stage2_features.py` | config, checkpoint | detections and refinement features on the train or val split, `OUT/<split>/` and `OUT/<split>.features.pkl` |
| `velocity_motion_state.py` | features of both splits, baseline predictions, motion labels, radar points | Table 5 and the velocity and motion-state numbers of Section IV-E |
| `fps_and_params.py` | DopFusion and baseline configs and checkpoints | parameter counts and inference time (GPU) |

`official_ap.py` and `strict_iou_ap.py` use the evaluation code of the benchmarks, as
`tools/test.py` does. `match_detections.py` and `moving_ap.py` implement the matching of Section
IV-A and are used only for results that the official code does not compute.

For example, the official AP over the band of one run and the Moving AP of its epoch 40:

```bash
python evaluation/predict_checkpoints.py configs/dopfusion/dopfusion_vod.py work_dirs/dopfusion_vod_run1
python evaluation/official_ap.py vod work_dirs/dopfusion_vod_run1/predictions
python evaluation/moving_ap.py work_dirs/dopfusion_vod_run1/predictions/epoch_40
```

The tools cache their results next to the folder they read, in files named after it.
`official_ap.py` and `strict_iou_ap.py` write the AP to `epoch_N.ap.json`. `match_detections.py`,
`moving_ap.py` and `velocity_motion_state.py` write the matched detections, with their motion
labels, to `epoch_N.records.pkl` (`OUT/<split>.records.pkl` for the output of
`dump_stage2_features.py`). When the predictions change, delete the cache files or add `--recompute`
to `official_ap.py`, `strict_iou_ap.py` or `match_detections.py`. Delete the `.records.pkl` files
also when the motion labels change or before using other labels with `--labels`.
`predict_checkpoints.py` skips an epoch whose prediction folder is not empty, unless `--overwrite`
is given.
