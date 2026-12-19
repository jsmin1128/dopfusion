"""Data transforms that attach the derived motion labels of Section III-D
(motion_labels/generate_labels.py) to the ground-truth boxes."""
import os
import pickle
from pathlib import Path

import numpy as np
import torch

from mmdet3d.datasets.transforms.formating import Pack3DDetInputs
from mmdet3d.registry import TRANSFORMS
from mmdet3d.structures import DepthInstance3DBoxes, LiDARInstance3DBoxes

CLASSES = ('Pedestrian', 'Cyclist', 'Car')
# Plausibility cap for urban traffic in m/s; faster labels are ignored.
SPEED_CAP = {'Pedestrian': 10.0, 'Cyclist': 15.0, 'Car': 30.0}


def associate(gt_xy: np.ndarray, gt_cls, cand_xy: np.ndarray, cand_cls,
              match_thr: float = 1.0) -> np.ndarray:
    """Match boxes to labeled objects within ``match_thr`` m and of the same class.

    Pairs are taken greedily in order of increasing BEV distance, one to one.
    Returns, for every box, the index of its labeled object or -1.
    """
    n, m = len(gt_xy), len(cand_xy)
    out = np.full(n, -1, dtype=np.int64)
    if n == 0 or m == 0:
        return out
    d = np.linalg.norm(gt_xy[:, None, :] - cand_xy[None, :, :], axis=2)
    pairs = [(d[i, j], i, j) for i in range(n) for j in range(m)
             if d[i, j] < match_thr and gt_cls[i] is not None
             and gt_cls[i] == cand_cls[j]]
    used_gt, used_cand = set(), set()
    for _, i, j in sorted(pairs):
        if i in used_gt or j in used_cand:
            continue
        out[i] = j
        used_gt.add(i)
        used_cand.add(j)
    return out


@TRANSFORMS.register_module()
class LoadMotionLabels:
    """Add ``gt_motion_labels`` (1 moving, 0 static, -1 no label) and ``gt_vel_labels``.

    Insert after ``LoadAnnotations3D`` and before the augmentation. The
    velocity label is the planar velocity in the radar frame (m/s) and is set
    only for moving objects.

    Args:
        frames_dir (str): Folder of per-frame label files ``{frame id}.pkl``.
        match_thr (float): Matching radius in m. Defaults to 1.0.
        speed_cap (bool): Ignore labels above ``SPEED_CAP``. Defaults to True.
        classes (tuple[str]): Class names in label order.
    """

    def __init__(self, frames_dir: str, match_thr: float = 1.0,
                 speed_cap: bool = True, classes=CLASSES):
        self.frames_dir = Path(frames_dir)
        self.match_thr = float(match_thr)
        self.speed_cap = bool(speed_cap)
        self.classes = tuple(classes)
        assert self.frames_dir.is_dir(), f'not a folder: {self.frames_dir}'

    def __call__(self, results: dict) -> dict:
        return self.transform(results)

    def transform(self, results: dict) -> dict:
        frame_id = os.path.splitext(
            os.path.basename(results['lidar_points']['lidar_path']))[0]
        n = len(results['gt_bboxes_3d'])
        motion = torch.full((n, ), -1, dtype=torch.long)
        vel = torch.zeros((n, 2), dtype=torch.float32)
        results['gt_motion_labels'] = motion
        results['gt_vel_labels'] = vel
        path = self.frames_dir / f'{frame_id}.pkl'
        if not path.exists():
            return results
        with open(path, 'rb') as f:
            frame = pickle.load(f)
        annos = frame.get('annotations') or []
        if n == 0 or not annos:
            return results
        # Masked frames (the first 10 of each clip and frames without a pose) carry no labels.
        masked = bool(frame.get('frame_masked', False))

        gt_xy = results['gt_bboxes_3d'].tensor[:, :2].numpy().astype(np.float64)
        labels = np.asarray(results['gt_labels_3d']).reshape(-1)
        gt_cls = [self.classes[int(c)] if 0 <= int(c) < len(self.classes)
                  else None for c in labels]
        cand_xy = np.array([a['center_radar'][:2] for a in annos],
                           dtype=np.float64).reshape(-1, 2)
        cand_cls = [a['class_name'] for a in annos]
        for i, j in enumerate(associate(gt_xy, gt_cls, cand_xy, cand_cls,
                                        self.match_thr)):
            if j < 0:
                continue
            a = annos[j]
            y = int(a.get('y_motion', -1))
            if not a.get('v_valid', False):
                y = -1
            elif self.speed_cap:
                cap = SPEED_CAP.get(a['class_name'])
                if cap is not None and float(a['speed']) > cap:
                    y = -1
            if masked:
                y = -1
            motion[i] = y
            if y == 1:
                vel[i] = torch.tensor(a['v_radar'][:2], dtype=torch.float32)
        return results

    def __repr__(self):
        return (f'{self.__class__.__name__}(frames_dir={self.frames_dir}, '
                f'match_thr={self.match_thr}, speed_cap={self.speed_cap})')


@TRANSFORMS.register_module()
class SyncMotionLabelsWithAug:
    """Apply the flip, rotation and scaling of the point-cloud augmentation to ``gt_vel_labels``.

    Insert after ``GlobalRotScaleTrans``. Translation does not change a
    velocity. Without augmentation keys the labels are left unchanged.
    """

    def __call__(self, results: dict) -> dict:
        return self.transform(results)

    def transform(self, results: dict) -> dict:
        vel = results.get('gt_vel_labels', None)
        if vel is None or len(vel) == 0:
            return results
        v = vel.clone() if isinstance(vel, torch.Tensor) else torch.as_tensor(
            np.array(vel), dtype=torch.float32)
        # A horizontal flip of LiDAR boxes negates y, a vertical flip negates x.
        if results.get('pcd_horizontal_flip', False):
            v[:, 1] = -v[:, 1]
        if results.get('pcd_vertical_flip', False):
            v[:, 0] = -v[:, 0]
        rot = results.get('pcd_rotation', None)
        if rot is not None:
            # Points are rotated as points @ pcd_rotation.
            v = v @ torch.as_tensor(np.asarray(rot), dtype=torch.float32)[:2, :2]
        scale = results.get('pcd_scale_factor', None)
        if scale is not None:
            v = v * float(scale)
        results['gt_vel_labels'] = v.to(torch.float32)
        return results

    def __repr__(self):
        return f'{self.__class__.__name__}()'


@TRANSFORMS.register_module()
class ObjectRangeFilterWithMotion:
    """``ObjectRangeFilter`` that also filters the motion and velocity labels."""

    def __init__(self, point_cloud_range):
        self.pcd_range = np.array(point_cloud_range, dtype=np.float32)

    def __call__(self, results: dict) -> dict:
        return self.transform(results)

    def transform(self, results: dict) -> dict:
        motion = results.pop('gt_motion_labels', None)
        vel = results.pop('gt_vel_labels', None)
        gt_bboxes_3d = results['gt_bboxes_3d']
        if isinstance(gt_bboxes_3d, (LiDARInstance3DBoxes, DepthInstance3DBoxes)):
            bev_range = self.pcd_range[[0, 1, 3, 4]]
        else:
            bev_range = self.pcd_range[[0, 2, 3, 5]]
        mask = gt_bboxes_3d.in_range_bev(bev_range)
        mask_np = mask.numpy().astype(bool)
        gt_bboxes_3d = gt_bboxes_3d[mask]
        gt_bboxes_3d.limit_yaw(offset=0.5, period=2 * np.pi)
        results['gt_bboxes_3d'] = gt_bboxes_3d
        results['gt_labels_3d'] = results['gt_labels_3d'][mask_np]
        if motion is not None:
            results['gt_motion_labels'] = motion[mask_np]
        if vel is not None:
            results['gt_vel_labels'] = vel[mask_np]
        return results

    def __repr__(self):
        return (f'{self.__class__.__name__}'
                f'(point_cloud_range={self.pcd_range.tolist()})')


@TRANSFORMS.register_module()
class Pack3DDetInputsWithMotion(Pack3DDetInputs):
    """``Pack3DDetInputs`` that also packs the motion and velocity labels into ``gt_instances_3d``."""

    def transform(self, results: dict) -> dict:
        motion = results.pop('gt_motion_labels', None)
        vel = results.pop('gt_vel_labels', None)
        packed = super().transform(results)
        if packed is not None:
            if motion is not None:
                packed['data_samples'].gt_instances_3d['gt_motion_labels'] = motion
            if vel is not None:
                packed['data_samples'].gt_instances_3d['gt_vel_labels'] = vel
        return packed
