# Data

The configs read all data from `data/` in the repository. Link the datasets there from where you
keep them; the files derived from them are written there too. The datasets are not redistributed
here; request them from their authors and follow their licenses.

## View-of-Delft (VoD)

Request the following from the [VoD dataset page](https://github.com/tudelft-iv/view-of-delft-dataset):

| Item | Used for |
|---|---|
| `view_of_delft_detection_PUBLIC.zip` (detection release, unpacks to `view_of_delft_PUBLIC/`) | training and evaluation |
| `label_2_with_track_ids.zip` (labels with track ids, unpacks to `label_2/`) | motion labels |
| `view_of_delft_prediction_PUBLIC.zip` (prediction release, unpacks to `vod_official/`) | motion labels (timestamps from `v1.0-trainval/`) |

The configs read the radar of five accumulated scans from `data/vod` and a single scan from
`data/vod_1scan`, in the layout of MSSF. Both take the images, labels and poses from the LiDAR
folder of the release:

```bash
VOD=/path/to/view_of_delft_PUBLIC
for name in vod vod_1scan; do
  radar=$([ $name = vod ] && echo radar_5frames || echo radar)
  for split in training testing; do
    mkdir -p data/$name/$split
    ln -sfn $VOD/radar/training/calib      data/$name/$split/calib
    ln -sfn $VOD/$radar/training/velodyne  data/$name/$split/velodyne
    ln -sfn $VOD/lidar/training/image_2    data/$name/$split/image_2
    ln -sfn $VOD/lidar/training/label_2    data/$name/$split/label_2
    ln -sfn $VOD/lidar/training/pose       data/$name/$split/pose
  done
  ln -sfn $VOD/lidar/ImageSets data/$name/ImageSets
  python tools/create_data.py vod --root-path data/$name --out-dir data/$name
done
```

`tools/create_data.py` writes the info files `kitti_infos_{train,val,trainval,test}.pkl` and
the points inside the camera view (`velodyne_reduced`). As in the release, `testing/` points to
the training folders, which hold the frames of every split.

The motion labels (`data/vod_motion_labels`) are derived from the labels with track ids and the
prediction release, as described in [motion_labels/README.md](../motion_labels/README.md).

## TJ4DRadSet

Request TJ4DRadSet from its [authors](https://github.com/TJRadarLab/TJ4DRadSet), and download
`tj4d_radar_vrc.tar.gz` (compensated radial velocity of every radar point) from the MSSF
[Hugging Face page](https://huggingface.co/EricLiuhhh/MSSF). The validation split of the configs
is the test split of TJ4DRadSet, so the labels of the test split are needed.

```bash
python tools/dataset_converters/prepare_tj4d.py --radar-dir /path/to/TJ4DRadSet_4DRadar \
    --image-dir /path/to/image_2 --label-dir /path/to/label_2 --vrc /path/to/tj4d_radar_vrc.tar.gz
python tools/create_data.py tj4d --root-path data/tj4d --out-dir data/tj4d
python tools/dataset_converters/convert_tj4d_7ch.py
python tools/dataset_converters/convert_tj4d_7ch.py --zero-raw-vr
```

`prepare_tj4d.py` writes nine-channel radar files: the eight released channels and the compensated
radial velocity. `create_data.py` writes the points inside the camera view (`velodyne_reduced`),
which the five-channel MSSF-PP config reads. `convert_tj4d_7ch.py` writes the seven-channel files
read by DopFusion and the seven-channel MSSF-PP (`velodyne_reduced_7ch`). With `--zero-raw-vr`, it
writes a copy with the raw radial velocity set to zero (`velodyne_reduced_7ch_novr`), read by
`dopfusion_tj4d_raw_doppler_zeroed.py`.

## Pretrained weights

The image backbone and FPN start from the HTC ResNet-50 weights trained on nuImages
(`htc_r50_fpn_coco-20e_20e_nuim`), listed in [configs/nuimages](../configs/nuimages/README.md):

```bash
mkdir -p checkpoints
wget -P checkpoints https://download.openmmlab.com/mmdetection3d/v0.1.0_models/nuimages_semseg/htc_r50_fpn_coco-20e_20e_nuim/htc_r50_fpn_coco-20e_20e_nuim_20201008_211415-d6c60a2c.pth
```

The MSSF-PP weights released for TJ4DRadSet (Table 3) are in `MSSF_ckpt.zip` on the MSSF
Hugging Face page, as `mssf_pp_tj4d/epoch_40.pth`.

## Layout

```
data/
    vod/                 five accumulated radar scans
    vod_1scan/           single radar scan
    vod_motion_labels/   written by motion_labels/
    tj4d/                TJ4DRadSet, arranged by prepare_tj4d.py
checkpoints/
    htc_r50_fpn_coco-20e_20e_nuim_20201008_211415-d6c60a2c.pth
```
