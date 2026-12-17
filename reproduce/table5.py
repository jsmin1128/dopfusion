"""Table 5 and Section IV-E: per-object radial velocity and motion state on the VoD validation set."""
import argparse
import os.path as osp
import sys

sys.path.insert(0, osp.join(osp.dirname(osp.dirname(osp.abspath(__file__))), 'evaluation'))
from velocity_motion_state import report  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--work-dirs', default='work_dirs')
    parser.add_argument('--features', help='default: WORK_DIRS/dopfusion_vod_run1/stage2_features')
    parser.add_argument('--baseline', help='default: WORK_DIRS/mssf_pp_vod_run1/predictions/epoch_40')
    parser.add_argument('--labels', default='data/vod_motion_labels')
    parser.add_argument('--radar-dir', default='data/vod/training/velodyne_reduced')
    args = parser.parse_args()
    from mmdet3d.utils import register_all_modules
    register_all_modules(init_default_scope=True)
    report(args.features or osp.join(args.work_dirs, 'dopfusion_vod_run1', 'stage2_features'),
           args.baseline or osp.join(args.work_dirs, 'mssf_pp_vod_run1', 'predictions', 'epoch_40'),
           args.labels, args.radar_dir)


if __name__ == '__main__':
    main()
