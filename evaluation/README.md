# Evaluation tools

These tools compute the results that `tools/test.py` does not: AP of saved detections over many
checkpoints, AP at the stricter IoU thresholds, Moving AP, the velocity and motion-state metrics,
and the runtime. Run them from the repository root. The scripts in [reproduce/](../reproduce)
combine them into the tables of the paper.

| Tool | Input | Output |
|---|---|---|
| `predict_checkpoints.py` | config, run folder with `epoch_N.pth` | detections of each checkpoint on the validation split, `RUN_DIR/predictions/epoch_N/` |
| `official_ap.py` | `RUN_DIR/predictions` | VoD AP11 and AP40 (EAA, DCA) or TJ4DRadSet moderate AP40, per checkpoint and as the band mean |
| `strict_iou_ap.py` | `RUN_DIR/predictions` | VoD AP at the stricter IoU thresholds of Table 2 |
| `match_detections.py` | one prediction folder, motion labels | detections matched to the ground truth, with the derived motion labels attached |
| `moving_ap.py` | prediction folders, motion labels | Moving AP; with `--paired-with`, the paired block bootstrap of Section IV-D |
| `dump_stage2_features.py` | config, checkpoint | detections and refinement features on the train or val split |
| `velocity_motion_state.py` | features of both splits, baseline predictions | Table 5 and the velocity and motion-state numbers of Section IV-E |
| `fps_and_params.py` | DopFusion and baseline configs and checkpoints | parameter counts and inference time (GPU) |

`official_ap.py` and `strict_iou_ap.py` use the evaluation code of the benchmarks, as
`tools/test.py` does. `match_detections.py` and `moving_ap.py` are used only for results that
the official code does not compute.

Example, for the band of one run:

```bash
python evaluation/predict_checkpoints.py configs/dopfusion/dopfusion_vod.py work_dirs/dopfusion_vod_run1
python evaluation/official_ap.py vod work_dirs/dopfusion_vod_run1/predictions
python evaluation/moving_ap.py work_dirs/dopfusion_vod_run1/predictions/epoch_40
```

`official_ap.py` and `match_detections.py` cache their results next to each prediction folder
(`epoch_N.ap.json`, `epoch_N.records.pkl`). Add `--recompute` to `official_ap.py`, or delete the
cache files, after the predictions change.
