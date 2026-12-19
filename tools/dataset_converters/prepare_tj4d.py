"""Arrange a TJ4DRadSet copy in the data/tj4d layout read by tools/create_data.py.

The radar files get the compensated radial velocity as a ninth channel. The folders calib,
image_2, label_2 and ImageSets are linked, not copied.
"""
import argparse
import os
import os.path as osp
import sys
import tarfile

import numpy as np


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--radar-dir', required=True,
                        help='4D radar release, with ImageSets/ and training/{calib,velodyne}')
    parser.add_argument('--image-dir', required=True, help='folder of the camera images (*.png)')
    parser.add_argument('--label-dir', required=True,
                        help='KITTI labels of all frames, test frames included (val = test)')
    parser.add_argument('--vrc', required=True, help='tj4d_radar_vrc.tar.gz from MSSF')
    parser.add_argument('--out', default='data/tj4d')
    return parser.parse_args()


def link(src, dst):
    src = osp.abspath(src)
    if osp.islink(dst):
        if os.readlink(dst) != src:
            sys.exit(f'{dst} already links to {os.readlink(dst)}')
    elif osp.exists(dst):
        sys.exit(f'{dst} exists and is not a link')
    else:
        os.symlink(src, dst)


def main():
    args = parse_args()
    out = args.out
    os.makedirs(osp.join(out, 'training', 'velodyne'), exist_ok=True)
    link(osp.join(args.radar_dir, 'ImageSets'), osp.join(out, 'ImageSets'))
    link(osp.join(args.radar_dir, 'training', 'calib'), osp.join(out, 'training', 'calib'))
    link(args.image_dir, osp.join(out, 'training', 'image_2'))
    link(args.label_dir, osp.join(out, 'training', 'label_2'))

    radar = osp.join(args.radar_dir, 'training', 'velodyne')
    frames = sorted(osp.splitext(f)[0] for f in os.listdir(radar))
    with open(osp.join(args.radar_dir, 'ImageSets', 'val.txt')) as f:
        val = f.read().split()
    no_label = [v for v in val if not osp.exists(osp.join(args.label_dir, v + '.txt'))]
    if no_label:
        sys.exit(f'{len(no_label)} validation frames have no label in {args.label_dir}; '
                 'the validation split of TJ4DRadSet is its test split, so its labels are needed')

    vrc_all = {}
    with tarfile.open(args.vrc) as tar:
        for member in tar:
            if member.isfile():
                name = osp.splitext(osp.basename(member.name))[0]
                vrc_all[name] = np.frombuffer(tar.extractfile(member).read(), dtype=np.float32)
    missing = sorted(set(frames) - set(vrc_all))
    if missing:
        sys.exit(f'{len(missing)} frames have no entry in {args.vrc}, e.g. {missing[0]}')

    counts, mismatched = [], []
    for i, frame in enumerate(frames):
        pts = np.fromfile(osp.join(radar, frame + '.bin'), dtype=np.float32).reshape(-1, 8)
        vrc = vrc_all[frame]
        if vrc.size != pts.shape[0]:
            mismatched.append(frame)
            continue
        # N x 9: the 8 released channels (x, y, z, V_r, range, power, alpha, beta) and the
        # compensated radial velocity of tj4d_radar_vrc.tar.gz.
        merged = np.concatenate([pts, vrc[:, None]], axis=1).astype(np.float32)
        path = osp.join(out, 'training', 'velodyne', frame + '.bin')
        if osp.exists(path):
            old = np.fromfile(path, dtype=np.float32)
            if old.size != merged.size or not np.array_equal(old.reshape(-1, 9), merged):
                sys.exit(f'{path} exists with different content')
        else:
            merged.tofile(path)
        counts.append(pts.shape[0])
        if (i + 1) % 1000 == 0:
            print(f'{i + 1}/{len(frames)}', flush=True)
    if mismatched:
        sys.exit(f'point counts differ from {args.vrc} in {len(mismatched)} frames, '
                 f'e.g. {mismatched[0]}')
    print(f'{len(frames)} frames, radar points per frame: median {np.median(counts):.0f}, '
          f'min {min(counts)}, max {max(counts)}')


if __name__ == '__main__':
    main()
