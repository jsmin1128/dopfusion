"""Section V (third limitation): detection rate of VoD ground-truth objects by their number of radar returns."""
import argparse
import glob
import os.path as osp
import pickle
import sys

import numpy as np
import torch

sys.path.insert(0, osp.join(osp.dirname(osp.dirname(osp.abspath(__file__))), 'evaluation'))
from official_ap import best_by_ap40_sum, run_ap  # noqa: E402

from mmdet3d.structures import LiDARInstance3DBoxes  # noqa: E402

CLASSES = ('Pedestrian', 'Cyclist', 'Car')
IOU_THR = (0.25, 0.25, 0.5)  # official VoD 3D IoU per class
BINS = (('no return', lambda n: n == 0), ('1-3 returns', lambda n: (n >= 1) & (n <= 3)),
        ('4 or more', lambda n: n >= 4))
BAND = list(range(32, 41))


def returns_in_box(points, box):
    """Accumulated radar points inside the BEV footprint of a box (x, y, z, l, w, h, yaw)."""
    d = points[:, :2] - box[:2]
    c, s = np.cos(-box[6]), np.sin(-box[6])
    lx = d[:, 0] * c - d[:, 1] * s
    ly = d[:, 0] * s + d[:, 1] * c
    return int(((np.abs(lx) <= box[3] / 2) & (np.abs(ly) <= box[4] / 2)).sum())


def detected(gt_boxes, gt_labels, boxes, scores, labels):
    """Ground truth matched by a detection of its class, greedily by score, one to one."""
    hit = np.zeros(len(gt_boxes), bool)
    if not len(gt_boxes) or not len(boxes):
        return hit
    iou = LiDARInstance3DBoxes.overlaps(
        LiDARInstance3DBoxes(torch.tensor(gt_boxes[:, :7], dtype=torch.float32)),
        LiDARInstance3DBoxes(torch.tensor(boxes[:, :7], dtype=torch.float32)), mode='iou').numpy()
    for c in range(len(CLASSES)):
        gi, di = np.where(gt_labels == c)[0], np.where(labels == c)[0]
        used = set()
        for d in di[np.argsort(-scores[di], kind='stable')]:
            best, j = 0.0, -1
            for g in gi:
                if g not in used and iou[g, d] > best:
                    best, j = iou[g, d], g
            if j >= 0 and best >= IOU_THR[c]:
                used.add(j)
                hit[j] = True
    return hit


def count(pred_dir):
    """{(bin, class): [detected, objects]} over all frames of a prediction folder."""
    out = {}
    files = sorted(glob.glob(osp.join(pred_dir, '*.pkl')),
                   key=lambda p: int(osp.basename(p).split('.')[0]))
    for path in files:
        with open(path, 'rb') as f:
            sample = pickle.load(f)[0]
        gt_boxes = sample.gt_instances_3d.bboxes_3d.tensor.cpu().numpy()
        gt_labels = sample.gt_instances_3d.labels_3d
        gt_labels = gt_labels.cpu().numpy() if torch.is_tensor(gt_labels) else np.asarray(gt_labels)
        keep = (gt_labels >= 0) & (gt_labels < len(CLASSES))
        gt_boxes, gt_labels = gt_boxes[keep], gt_labels[keep]
        if not len(gt_boxes):
            continue
        points = np.fromfile(sample.metainfo['lidar_path'], dtype=np.float32).reshape(-1, 7)
        n = np.array([returns_in_box(points, b) for b in gt_boxes])
        pred = sample.pred_instances_3d
        hit = detected(gt_boxes, gt_labels, pred.bboxes_3d.tensor.cpu().numpy(),
                       pred.scores_3d.cpu().numpy(), pred.labels_3d.cpu().numpy())
        for name, in_bin in BINS:
            for c in range(len(CLASSES)):
                k = in_bin(n) & (gt_labels == c)
                a = out.setdefault((name, CLASSES[c]), [0, 0])
                a[0] += int((hit & k).sum())
                a[1] += int(k.sum())
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--work-dirs', default='work_dirs')
    parser.add_argument('--baseline', help='default: WORK_DIRS/mssf_pp_vod_run1/predictions/epoch_40')
    args = parser.parse_args()
    from mmdet3d.utils import register_all_modules
    register_all_modules(init_default_scope=True)

    root = osp.join(args.work_dirs, 'dopfusion_vod_run1', 'predictions')
    reported = best_by_ap40_sum(run_ap('vod', root, BAND))
    models = {f'DopFusion, epoch {reported}': osp.join(root, f'epoch_{reported}'),
              'MSSF-PP reproduction': args.baseline or osp.join(
                  args.work_dirs, 'mssf_pp_vod_run1', 'predictions', 'epoch_40')}
    print('Ground-truth objects detected by any output detection of their class '
          '(official 3D IoU, greedy one-to-one by score)')
    for name, pred_dir in models.items():
        counts = count(pred_dir)
        total = sum(v[1] for v in counts.values())
        print(name)
        for bin_name, _ in BINS:
            det = sum(counts[(bin_name, c)][0] for c in CLASSES)
            obj = sum(counts[(bin_name, c)][1] for c in CLASSES)
            print(f'  {bin_name:12s}: {det} of {obj} ({100 * det / obj:.1f}%), '
                  f'{100 * obj / total:.1f}% of the ground truth; ' + ', '.join(
                      f'{c} {counts[(bin_name, c)][0]}/{counts[(bin_name, c)][1]}' for c in CLASSES))


if __name__ == '__main__':
    main()
