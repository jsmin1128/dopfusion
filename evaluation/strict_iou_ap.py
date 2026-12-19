"""AP on VoD at the stricter IoU thresholds of Table 2.

The thresholds are 0.7 for cars and 0.5 for pedestrians and cyclists. The values come from the
same evaluation call as official_ap.py.
"""
import argparse

from official_ap import parse_epochs, print_vod, run_ap


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('predictions', help='folder with epoch_N subfolders')
    parser.add_argument('--epochs', default='32-40')
    parser.add_argument('--ann-file', help='default: data/vod/kitti_infos_val.pkl')
    parser.add_argument('--recompute', action='store_true')
    args = parser.parse_args()
    from mmdet3d.utils import register_all_modules
    register_all_modules(init_default_scope=True)
    per_epoch = run_ap('vod', args.predictions, parse_epochs(args.epochs), args.ann_file,
                       args.recompute)
    print_vod(per_epoch, strict=True)


if __name__ == '__main__':
    main()
