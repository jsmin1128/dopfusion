"""Section IV-F: the Doppler cue below the object scale, in 0.32 m BEV cells and in camera frustums."""
import argparse
import os.path as osp
import pickle
import sys

import numpy as np
from sklearn.metrics import roc_auc_score

sys.path.insert(0, osp.join(osp.dirname(osp.dirname(osp.abspath(__file__))), 'evaluation'))
from match_detections import load_records  # noqa: E402

# BEV grid of the radar input range (x 0 to 51.2 m, y -25.6 to 25.6 m), 160 x 160 cells of 0.32 m.
GRID, X_MAX, Y_MIN, Y_MAX = 160, 51.2, -25.6, 25.6
MIN_POINTS = 3  # points per cell
BACKGROUND, STATIC, MOVING, UNLABELED = 0, 1, 2, 3


def load_points(radar_dir, frame):
    return np.fromfile(osp.join(radar_dir, f'{frame}.bin'), dtype=np.float32).reshape(-1, 7)


def in_box(xy, box):
    d = xy - box[:2]
    c, s = np.cos(-box[6]), np.sin(-box[6])
    lx = d[:, 0] * c - d[:, 1] * s
    ly = d[:, 0] * s + d[:, 1] * c
    return (np.abs(lx) <= box[3] / 2) & (np.abs(ly) <= box[4] / 2)


def cell_auc(frames, radar_dir):
    """AUC of the mean |v_rc| of a cell, moving-object cells against background cells.

    Cells with at least MIN_POINTS points take the majority group of their points: background,
    or inside a static, moving or unlabeled annotation box. Cells of unlabeled boxes are left
    out, and static cells are only counted.
    """
    values = {BACKGROUND: [], STATIC: [], MOVING: []}
    for f in frames:
        points = load_points(radar_dir, f['frame'])
        group = np.zeros(len(points), int)
        for g in f['gts']:
            gid = MOVING if g['y'] == 1 else STATIC if g['y'] == 0 else UNLABELED
            group[in_box(points[:, :2], g['box']) & (group == BACKGROUND)] = gid
        col = np.clip((points[:, 0] / X_MAX * GRID).astype(int), 0, GRID - 1)
        row = np.clip(((points[:, 1] - Y_MIN) / (Y_MAX - Y_MIN) * GRID).astype(int), 0, GRID - 1)
        cell = row * GRID + col
        for cid in np.unique(cell):
            k = cell == cid
            if k.sum() < MIN_POINTS:
                continue
            gid = np.bincount(group[k], minlength=4).argmax()
            if gid != UNLABELED:
                values[gid].append(float(np.abs(points[k, 5]).mean()))
    pos, neg = np.array(values[MOVING]), np.array(values[BACKGROUND])
    auc = roc_auc_score(np.r_[np.ones(len(pos)), np.zeros(len(neg))], np.r_[pos, neg])
    return auc, {name: len(values[g]) for name, g in
                 (('moving', MOVING), ('static', STATIC), ('background', BACKGROUND))}


def frustum_outside_share(ann_file, radar_dir, max_frames=None):
    """For each object with one to five returns: share of the returns in its camera frustum that
    lie outside the object. The frustum is the 2D box of the projected 3D box corners."""
    with open(ann_file, 'rb') as f:
        infos = pickle.load(f)['data_list']
    shares, used = [], 0
    for info in infos:
        if max_frames and used >= max_frames:
            break
        objects = [i for i in info['instances'] if i['bbox_label_3d'] in (0, 1, 2)]
        if not objects:
            continue
        used += 1
        points = load_points(radar_dir, f'{int(info["sample_idx"]):05d}')
        cam_to_lidar = np.linalg.inv(np.array(info['images']['R0_rect'])
                                     @ np.array(info['lidar_points']['Tr_velo_to_cam']))
        lidar2img = np.array(info['images']['CAM2']['lidar2img'])
        ph = np.c_[points[:, :3], np.ones(len(points))] @ lidar2img.T
        pu = ph[:, 0] / np.clip(ph[:, 2], 1e-3, None)
        pv = ph[:, 1] / np.clip(ph[:, 2], 1e-3, None)
        front = ph[:, 2] > 0.5
        for obj in objects:
            x, y, z, l, h, w, ry = obj['bbox_3d']  # rectified camera frame, bottom center
            c = cam_to_lidar @ np.array([x, y, z, 1.0])
            box = np.array([c[0], c[1], c[2], l, w, h, -ry - np.pi / 2])
            inside = in_box(points[:, :2], box)
            if not 1 <= inside.sum() <= 5:
                continue
            rot = np.array([[np.cos(box[6]), -np.sin(box[6])], [np.sin(box[6]), np.cos(box[6])]])
            footprint = np.array([[l, w], [l, -w], [-l, -w], [-l, w]]) / 2 @ rot.T + box[:2]
            corners = np.array([[cx, cy, box[2] - h / 2 + dz, 1.0]
                                for dz in (0.0, h) for cx, cy in footprint]) @ lidar2img.T
            depth = np.clip(corners[:, 2], 1e-3, None)
            cu, cv = corners[:, 0] / depth, corners[:, 1] / depth
            fr = (front & (pu >= cu.min()) & (pu <= cu.max())
                  & (pv >= cv.min()) & (pv <= cv.max()))
            if fr.any():
                shares.append(float((~inside[fr]).mean()))
    return np.array(shares), used


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--work-dirs', default='work_dirs')
    parser.add_argument('--labels', default='data/vod_motion_labels')
    parser.add_argument('--radar-dir', default='data/vod/training/velodyne_reduced')
    parser.add_argument('--ann-file', default='data/vod/kitti_infos_val.pkl')
    # The paper measures the frustums over the first 300 validation frames with objects.
    parser.add_argument('--frustum-frames', type=int, default=300,
                        help='first N validation frames with objects; 0 for all')
    args = parser.parse_args()
    from mmdet3d.utils import register_all_modules
    register_all_modules(init_default_scope=True)

    # Ground-truth boxes and motion labels from the matcher records of any prediction folder.
    frames = load_records(osp.join(args.work_dirs, 'dopfusion_vod_run1', 'predictions',
                                   'epoch_40'), args.labels)
    auc, n = cell_auc(frames, args.radar_dir)
    print(f'0.32 m BEV cells with at least {MIN_POINTS} points ({n}): mean |v_rc| separates '
          f'moving-object cells from background cells with AUC {auc:.3f}')
    shares, used = frustum_outside_share(args.ann_file, args.radar_dir, args.frustum_frames)
    print(f'Camera frustums of {len(shares)} objects with 1-5 returns ({used} frames): median '
          f'share of the frustum returns outside the object {100 * np.median(shares):.0f}%')


if __name__ == '__main__':
    main()
