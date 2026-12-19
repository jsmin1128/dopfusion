# Motion labels for View-of-Delft

VoD has no velocity annotation. These scripts derive a planar velocity and a motion-state label
(moving, static or unknown) for every annotated object from the official 3D boxes and their track
ids, as described in Section III-D of the paper. DopFusion uses them in training (the radial
velocity it outputs is read from the Doppler and needs no labels), and `evaluation/` uses them for
Moving AP and the velocity and motion-state metrics.

## Inputs

| Input | Where it comes from |
|---|---|
| `view_of_delft_PUBLIC/` | VoD detection release. The scripts read `lidar/training/pose`, `lidar/training/calib`, `radar_5frames/training/calib` and `radar_5frames/ImageSets`. |
| Labels with track ids | `label_2_with_track_ids.zip`, released separately by the VoD team, with the track id in the second (truncation) column. Unpack it to its own folder, where it holds `label_2/`; the detection data keep the released `lidar/training/label_2`. |
| VoD prediction set | `vod_official/v1.0-trainval/` of the VoD prediction release (nuScenes format). `build_frame_timestamps.py` matches its ego poses to the VoD frames to give every frame a timestamp. |

See [docs/data.md](../docs/data.md) for how to request the data.

## Generate

```bash
python motion_labels/build_frame_timestamps.py \
    --vod-root /path/to/view_of_delft_PUBLIC \
    --prediction-root /path/to/vod_official/v1.0-trainval
python motion_labels/generate_labels.py \
    --vod-root /path/to/view_of_delft_PUBLIC \
    --track-labels /path/to/label_2_with_track_ids/label_2
```

Run them in this order, because `generate_labels.py` reads the `frame_timestamps.json` written by
the first. Both write to `data/vod_motion_labels/`, where the configs expect the labels. No GPU is
needed.

## Check

```bash
cd data/vod_motion_labels
head -4 ../../motion_labels/checksums.sha256 | sha256sum -c   # rounded tables and counts
sha256sum -c ../../motion_labels/checksums.sha256              # every file
cd ../..
python motion_labels/check_doppler.py
```

The first four files (`objects.csv`, `tracks.csv`, `frame_index.csv`, `_summary.json`) hold rounded
values and counts, so they should match on any machine. The frame files and
`frame_timestamps.json` store unrounded floating-point values; they match byte for byte only in
the software environment of [docs/install.md](../docs/install.md), and elsewhere they may differ
in the last digits.

`check_doppler.py` compares the labels with the radar, which they were not derived from. For each
object moving at 1 m/s or more with at least three current-scan radar points in its box, it projects
the derived velocity on the radar line of sight and compares it with the signed compensated radial
velocity of the point whose magnitude is at the 90th percentile among these current-scan points. It
reads the radar scans from `data/vod` and prints the correlation, sign agreement and error per
class. Section III-D of the paper reports the `all` row.

## Label rules

- A track is a (clip, track id) pair, followed in the odometry frame of the pose files.
  `odomToCamera` maps camera to odometry coordinates, despite its name.
- The window of frame f is the run of consecutive observations of the track within f ± 5 frames.
  It ends at a frame where the object is not annotated, at a masked frame, or at a timestamp gap
  larger than 0.15 s.
- With at least 7 observations in the window, the velocity is the component-wise median of the
  displacement rates of all observation pairs at least 5 frames apart (Theil–Sen). With fewer, the
  object has no velocity.
- Motion state: moving at 0.5 m/s or more, static at 0.2 m/s or less, unknown (-1) in between or
  without a velocity.
- The first 10 frames of every clip and frames without a pose are masked: their objects get no
  velocity and are not used in other windows.
- Objects whose derived speed exceeds 10 m/s (pedestrian), 15 m/s (cyclist) or 30 m/s (car) are
  ignored in training and skipped by the velocity metrics. The label files keep them.

## Output

| File | Content |
|---|---|
| `frames/<frame>.pkl` | Per frame: clip, split, timestamp and mask, and for each annotation the label fields, box centers in camera, odometry, LiDAR and radar coordinates, the velocity (`v_odom`, `v_radar`, `v_lidar`, `speed`), `y_motion` and the window (`n_obs`, `n_pairs`, `win_first`, `win_last`). |
| `objects.csv` | One row per annotation, rounded. |
| `tracks.csv` | One row per track, with the median and 90th-percentile speed. |
| `frame_index.csv` | Clip, split, timestamp and mask of every frame. |
| `frame_timestamps.json` | Frame-to-sample assignment from `build_frame_timestamps.py`. |
| `_summary.json` | Rule parameters and counts. |

The training pipeline (`LoadMotionLabels` in `mmdet3d/models/dopfusion/motion_label_transforms.py`)
matches each ground-truth box, one to one, to a label of the same class within 1 m.
