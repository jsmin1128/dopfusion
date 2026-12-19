"""Section IV-E: motion-state heads learned from the refinement features, by capacity."""
import argparse
import os.path as osp
import sys

import numpy as np
import torch

sys.path.insert(0, osp.join(osp.dirname(osp.dirname(osp.abspath(__file__))), 'evaluation'))
from velocity_motion_state import (fit_motion_head, load_splits,  # noqa: E402
                                   motion_metrics)

# Fitted as in Table 5 (training split, 10% of its frames held out for model selection). The
# heads with a hidden layer train for 2,000 epochs instead of 300, so that they are not
# under-trained. The head with object cues is the diagnostic fit, excluded from model
# selection in advance.
EPOCHS = 2000


def object_cues(S):
    """Range, bearing, box size and candidate-box p90 of each detection."""
    box = np.stack(S['box']).astype(float)
    r = np.linalg.norm(box[:, :2], axis=1)
    az = np.arctan2(box[:, 1], box[:, 0])
    cues = np.stack([r / 50.0, np.sin(az), np.cos(az), box[:, 3], box[:, 4], box[:, 5],
                     S['p90_candidate'].astype(float)], axis=1)
    return cues.astype(np.float32)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--work-dirs', default='work_dirs')
    parser.add_argument('--features', help='default: WORK_DIRS/dopfusion_vod_run1/stage2_features')
    parser.add_argument('--labels', default='data/vod_motion_labels')
    parser.add_argument('--radar-dir', default='data/vod/training/velodyne_reduced')
    args = parser.parse_args()
    from mmdet3d.utils import register_all_modules
    register_all_modules(init_default_scope=True)

    features = args.features or osp.join(args.work_dirs, 'dopfusion_vod_run1', 'stage2_features')
    T, V = load_splits(features, args.labels, args.radar_dir)
    mt, mv = np.isin(T['y'], [0, 1]), np.isin(V['y'], [0, 1])
    inputs = {'features': (T['feats'], V['feats']),
              'features and object cues': (np.concatenate([T['feats'], object_cues(T)], 1),
                                           np.concatenate([V['feats'], object_cues(V)], 1))}
    heads = [('linear', 'features', (), 300),
             ('one hidden layer of 256', 'features', (256, ), EPOCHS),
             ('one hidden layer of 256', 'features and object cues', (256, ), EPOCHS)]
    linear_params = None
    for name, inp, hidden, epochs in heads:
        gt, gv = inputs[inp]
        head = fit_motion_head(gt[mt], T['p90_candidate'][mt], T['y'][mt].astype(float),
                               T['frame'][mt], anchored=False, epochs=epochs, hidden=hidden)
        n = sum(p.numel() for p in head.parameters())
        linear_params = linear_params or n
        with torch.no_grad():
            s = head(torch.tensor(gv[mv]), torch.tensor(V['p90_candidate'][mv])).numpy()
        m = motion_metrics(V['y'][mv].astype(int), V['cls'][mv], s.astype(float))
        print(f'{name}, {inp} ({epochs} epochs): {n} parameters ({n / linear_params:.0f} x the '
              f'linear head), validation AUC {m["mean"]["roc"]:.4f} (cars {m["Car"]["roc"]:.4f}, '
              f'pedestrians {m["Pedestrian"]["roc"]:.4f})')


if __name__ == '__main__':
    main()
