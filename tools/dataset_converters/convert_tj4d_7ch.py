"""Convert TJ4DRadSet radar points to the 7-channel layout of the VoD configs.

The input is training/velodyne_reduced written by tools/create_data.py (N x 9).
"""
import argparse
import os
import os.path as osp

import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--root', default='data/tj4d')
    parser.add_argument('--zero-raw-vr', action='store_true')
    args = parser.parse_args()

    src = osp.join(args.root, 'training', 'velodyne_reduced')
    dst = osp.join(args.root, 'training',
                   'velodyne_reduced_7ch_novr' if args.zero_raw_vr else 'velodyne_reduced_7ch')
    os.makedirs(dst, exist_ok=True)
    names = sorted(os.listdir(src))
    for name in names:
        pts = np.fromfile(osp.join(src, name), dtype=np.float32).reshape(-1, 9)
        # VoD layout: x, y, z, RCS, v_r, v_rc, scan age. TJ4DRadSet: x, y, z, power, V_r, V_r
        # compensated, and scan age 0 (single scans). Power keeps its released scale.
        out = np.concatenate([pts[:, [0, 1, 2, 5, 3, 8]],
                              np.zeros((pts.shape[0], 1), np.float32)], axis=1).astype(np.float32)
        # Raw v_r = 0 (Table 3): the model reads the information of the 5-channel MSSF-PP input.
        if args.zero_raw_vr:
            out[:, 4] = 0.0
        out.tofile(osp.join(dst, name))
    print(f'{len(names)} files written to {dst}')


if __name__ == '__main__':
    main()
