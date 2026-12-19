"""Official AP of saved detections (Tables 1 to 3, Fig. 4).

VoD AP11 and AP40 at the official and the strict IoU thresholds, and TJ4DRadSet moderate AP40.
Results are cached as epoch_N.ap.json next to each prediction folder.
"""
import argparse
import glob
import json
import logging
import os.path as osp
import pickle
import statistics
import tempfile

from mmengine.logging import MMLogger
from mmengine.structures import InstanceData

VOD_CLASSES = ('Pedestrian', 'Cyclist', 'Car')
TJ4D_CLASSES = ('Pedestrian', 'Cyclist', 'Car', 'Truck')
# TJ4DRadSet IoU thresholds as in the MSSF paper: 0.5 (strict) for cars and
# trucks, 0.25 (loose) for pedestrians and cyclists.
TJ4D_IOU = {'Pedestrian': 'loose', 'Cyclist': 'loose', 'Car': 'strict',
            'Truck': 'strict'}
DEFAULT_ANN = {'vod': 'data/vod/kitti_infos_val.pkl',
               'tj4d': 'data/tj4d/kitti_infos_val.pkl'}


def frame_files(pred_dir):
    files = glob.glob(osp.join(pred_dir, '*.pkl'))
    if not files:
        raise FileNotFoundError(f'no predictions in {pred_dir}')
    return sorted(files, key=lambda p: int(osp.basename(p).split('.')[0]))


def run_metric(metric, pred_dir):
    MMLogger.get_instance('official_ap', log_level=logging.ERROR)
    for path in frame_files(pred_dir):
        with open(path, 'rb') as f:
            sample = pickle.load(f)[0]
        if 'pred_instances' not in sample:
            sample.pred_instances = InstanceData()
        metric.process(None, [sample.to_dict()])
    return metric.compute_metrics(metric.results)


def vod_ap(pred_dir, ann_file=DEFAULT_ANN['vod']):
    """{'EAA'|'DCA': {'AP11'|'AP40'|'AP11_strict'|'AP40_strict': {class: AP, 'mAP': mean}}}."""
    from mmdet3d.evaluation.metrics.vod_metric import VODMetric
    with tempfile.TemporaryDirectory() as tmp:
        metric = VODMetric(ann_file=ann_file, metric='bbox',
                           pklfile_prefix=osp.join(tmp, 'results'))
        metric.dataset_meta = {'classes': list(VOD_CLASSES)}
        raw = run_metric(metric, pred_dir)
    out = {}
    for region, name in (('entire_area', 'EAA'), ('roi', 'DCA')):
        out[name] = {}
        for suffix, ap in (('', 'AP11'), ('_r40', 'AP40')):
            for strict in ('', '_strict'):
                per = {c: raw[f'pred_instances_3d/{region}/{c}_3d_all{suffix}{strict}']
                       for c in VOD_CLASSES}
                per['mAP'] = sum(per.values()) / len(VOD_CLASSES)
                out[name][ap + strict] = per
        # mAP as reported by the evaluation code, from the unrounded class APs.
        out[name]['AP11']['mAP'] = raw[f'pred_instances_3d/{region}/map']
    return out


def tj4d_ap(pred_dir, ann_file=DEFAULT_ANN['tj4d']):
    """{'3D'|'BEV': {class: AP, 'mAP': AP}} at the moderate level (0-70 m)."""
    from mmdet3d.evaluation.metrics.tj4d_metric import TJ4DMetric
    with tempfile.TemporaryDirectory() as tmp:
        metric = TJ4DMetric(ann_file=ann_file, metric='bbox',
                            pklfile_prefix=osp.join(tmp, 'results'))
        metric.dataset_meta = {'classes': list(TJ4D_CLASSES)}
        raw = run_metric(metric, pred_dir)
    out = {}
    for mod in ('3D', 'BEV'):
        out[mod] = {c: raw[f'pred_instances_3d/KITTI/{c}_{mod}_moderate_{TJ4D_IOU[c]}']
                    for c in TJ4D_CLASSES}
        out[mod]['mAP'] = raw[f'pred_instances_3d/KITTI/Overall_{mod}_moderate']
    return out


def checkpoint_ap(dataset, pred_dir, ann_file=None, recompute=False):
    cache = pred_dir.rstrip('/') + '.ap.json'
    if osp.isfile(cache) and not recompute:
        with open(cache) as f:
            return json.load(f)
    ann_file = ann_file or DEFAULT_ANN[dataset]
    result = vod_ap(pred_dir, ann_file) if dataset == 'vod' else tj4d_ap(pred_dir, ann_file)
    with open(cache, 'w') as f:
        json.dump(result, f, indent=1)
    return result


def run_ap(dataset, pred_root, epochs, ann_file=None, recompute=False):
    """{epoch: checkpoint_ap} for PRED_ROOT/epoch_N."""
    return {e: checkpoint_ap(dataset, osp.join(pred_root, f'epoch_{e}'), ann_file, recompute)
            for e in epochs}


def get(result, path):
    """Value at a key path such as 'EAA/AP40/mAP'."""
    for key in path.split('/'):
        result = result[key]
    return result


def mean_std(values):
    """Mean and population standard deviation, as in the band rows of the paper."""
    values = list(values)
    return statistics.mean(values), statistics.pstdev(values)


def ap40_sum(result):
    """Checkpoint selection rule of Section IV-A: EAA AP40 + DCA AP40."""
    return result['EAA']['AP40']['mAP'] + result['DCA']['AP40']['mAP']


def best_by_ap40_sum(per_epoch):
    return max(per_epoch, key=lambda e: ap40_sum(per_epoch[e]))


def parse_epochs(text):
    epochs = []
    for part in text.split(','):
        lo, _, hi = part.partition('-')
        epochs += list(range(int(lo), int(hi or lo) + 1))
    return epochs


def print_vod(per_epoch, strict=False):
    keys = (['EAA/AP40_strict/mAP', 'DCA/AP40_strict/mAP', 'EAA/AP11_strict/mAP',
             'DCA/AP11_strict/mAP'] if strict else
            ['EAA/AP11/mAP', 'DCA/AP11/mAP', 'EAA/AP40/mAP', 'DCA/AP40/mAP'])
    print('epoch  ' + '  '.join(f'{k:>20s}' for k in keys))
    for e, r in per_epoch.items():
        print(f'{e:5d}  ' + '  '.join(f'{get(r, k):20.2f}' for k in keys))
    rows = []
    for k in keys:
        m, s = mean_std(get(r, k) for r in per_epoch.values())
        rows.append(f'{m:14.2f} ± {s:4.2f}')
    print(' mean  ' + '  '.join(rows))
    if not strict:
        best = best_by_ap40_sum(per_epoch)
        print(f'highest EAA AP40 + DCA AP40: epoch {best}')
        for region in ('EAA', 'DCA'):
            for ap in ('AP11', 'AP40'):
                r = per_epoch[best][region][ap]
                print(f'  {region} {ap}: ' + '  '.join(
                    f'{c} {r[c]:.2f}' for c in VOD_CLASSES + ('mAP', )))


def print_tj4d(per_epoch):
    print('epoch  ' + '  '.join(f'{m} {c:>10s}' for m in ('3D', 'BEV')
                                for c in TJ4D_CLASSES + ('mAP', )))
    for e, r in per_epoch.items():
        print(f'{e:5d}  ' + '  '.join(f'{r[m][c]:13.2f}' for m in ('3D', 'BEV')
                                      for c in TJ4D_CLASSES + ('mAP', )))
    for m in ('3D', 'BEV'):
        mean, std = mean_std(r[m]['mAP'] for r in per_epoch.values())
        print(f'{m} mAP mean over {len(per_epoch)} checkpoints: {mean:.2f} ± {std:.2f}')


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('dataset', choices=['vod', 'tj4d'])
    parser.add_argument('predictions', help='folder with epoch_N subfolders')
    parser.add_argument('--epochs', default='32-40')
    parser.add_argument('--ann-file', help='default: data/<dataset>/kitti_infos_val.pkl')
    parser.add_argument('--recompute', action='store_true')
    args = parser.parse_args()
    from mmdet3d.utils import register_all_modules
    register_all_modules(init_default_scope=True)
    per_epoch = run_ap(args.dataset, args.predictions, parse_epochs(args.epochs),
                       args.ann_file, args.recompute)
    if args.dataset == 'vod':
        print_vod(per_epoch)
    else:
        print_tj4d(per_epoch)


if __name__ == '__main__':
    main()
