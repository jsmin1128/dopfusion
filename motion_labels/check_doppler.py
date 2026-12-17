"""Compare the derived velocities with the radar Doppler measurement (Section III-D)."""
import argparse
import glob
import math
import os.path as osp
import pickle
from collections import defaultdict

import numpy as np

CLASSES = ('Car', 'Pedestrian', 'Cyclist', 'rider', 'moped_scooter')


def read_calib_tr(path):
    with open(path) as f:
        for line in f.read().splitlines():
            if line.startswith('Tr_velo_to_cam'):
                T = np.eye(4)
                T[:3, :] = np.array(line.split(':', 1)[1].split(), float).reshape(3, 4)
                return T
    raise ValueError(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--labels', default='data/vod_motion_labels', help='output of generate_labels.py')
    parser.add_argument('--radar-root', default='data/vod',
                        help='radar_5frames folder of VoD (training/velodyne, training/calib)')
    args = parser.parse_args()

    # Objects with a valid derived speed of at least 1 m/s and at least 3 current-scan radar points
    # in the annotated box: the derived velocity on the line of sight against the signed v_rc at
    # the 90th percentile of |v_rc| in the box.
    pairs = defaultdict(list)
    for path in sorted(glob.glob(osp.join(args.labels, 'frames', '*.pkl'))):
        with open(path, 'rb') as f:
            frame = pickle.load(f)
        objs = [a for a in frame['annotations']
                if a['v_valid'] and a['speed'] >= 1.0 and a['class_name'] in CLASSES]
        if not objs:
            continue
        name = frame['frame']
        pts = np.fromfile(osp.join(args.radar_root, 'training', 'velodyne', name + '.bin'),
                          dtype=np.float32).reshape(-1, 7)
        rot = np.linalg.inv(read_calib_tr(osp.join(args.radar_root, 'training', 'calib', name + '.txt')))[:3, :3]
        current = pts[:, 6] == 0
        for a in objs:
            c = np.array(a['center_radar'])
            u = c[:2] / max(np.hypot(c[0], c[1]), 1e-6)
            v_los = float(np.dot(np.array(a['v_radar']), u))
            # Box length axis: R_y(rot_y) x in camera coordinates, rotated to the radar frame.
            h = (rot @ np.array([math.cos(a['rot_y']), 0.0, -math.sin(a['rot_y'])]))[:2]
            yaw = math.atan2(h[1], h[0])
            length, width = a['dims_hwl'][2], a['dims_hwl'][1]
            dx, dy = pts[:, 0] - c[0], pts[:, 1] - c[1]
            lx = dx * math.cos(yaw) + dy * math.sin(yaw)
            ly = -dx * math.sin(yaw) + dy * math.cos(yaw)
            inside = current & (np.abs(lx) <= length / 2) & (np.abs(ly) <= width / 2)
            if inside.sum() < 3:
                continue
            v = pts[inside, 5]
            p90 = float(v[np.argsort(np.abs(v))][int(math.floor((len(v) - 1) * 0.9))])
            pairs[a['class_name']].append((v_los, p90))
            pairs['all'].append((v_los, p90))

    print(f"{'class':14s} {'n':>6s} {'pearson':>8s} {'sign':>6s} {'sign*':>6s} {'MAE':>6s} {'median':>7s}")
    for cls in CLASSES + ('all',):
        if not pairs[cls]:
            continue
        g, p = np.array(pairs[cls]).T
        big = np.abs(g) >= 0.5
        print(f'{cls:14s} {len(g):6d} {np.corrcoef(g, p)[0, 1]:8.3f} {np.mean(np.sign(g) == np.sign(p)):6.3f} '
              f'{np.mean(np.sign(g[big]) == np.sign(p[big])):6.3f} {np.mean(np.abs(g - p)):6.3f} '
              f'{np.median(np.abs(g - p)):7.3f}')
    print('sign: sign agreement; sign*: the same for line-of-sight speeds of at least 0.5 m/s; '
          'MAE and median absolute error in m/s. "all" includes rider boxes, which duplicate cyclists.')


if __name__ == '__main__':
    main()
