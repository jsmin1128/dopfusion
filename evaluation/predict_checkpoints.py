"""Run the checkpoints of one training run on the validation split and save the detections.

The detections of epoch N go to RUN_DIR/predictions/epoch_N/{index}.pkl, the format of
tools/test.py --output_detsample_dir.
"""
import argparse
import os
import os.path as osp
import time

import torch
from mmengine import dump
from mmengine.config import Config, DictAction
from mmengine.runner import Runner, load_checkpoint

from mmdet3d.registry import MODELS
from mmdet3d.utils import register_all_modules


def parse_epochs(text):
    """'32-40' -> [32, ..., 40]; '35,40' -> [35, 40]."""
    epochs = []
    for part in text.split(','):
        if '-' in part:
            lo, hi = part.split('-')
            epochs += list(range(int(lo), int(hi) + 1))
        else:
            epochs.append(int(part))
    return epochs


def to_saved_sample(sample):
    """Same fields as the visualization hook of tools/test.py."""
    out = sample.cpu()
    if 'img_std' in out.all_keys():
        out.pop('img_std')
        out.pop('img_mean')
    for key in ('centroids', 'seg_preds'):
        if key in out.keys():
            out.pop(key)
    out.pred_instances_3d.bboxes_3d = out.pred_instances_3d.bboxes_3d.cpu()
    out.gt_instances_3d.bboxes_3d = out.eval_ann_info['gt_bboxes_3d']
    out.gt_instances_3d.labels_3d = out.eval_ann_info['gt_bboxes_labels']
    return out


def load_weights(model, path):
    """Load a checkpoint and return the names of missing and unexpected parameters."""
    ckpt = load_checkpoint(model, path, map_location='cpu', strict=False,
                           logger='silent')
    state = ckpt.get('state_dict', ckpt)
    own = model.state_dict()
    missing = [k for k in own if k not in state]
    unexpected = [k for k in state if k not in own]
    return missing, unexpected


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('config')
    parser.add_argument('run_dir', help='folder with epoch_N.pth')
    parser.add_argument('--epochs', default='32-40')
    parser.add_argument('--checkpoint',
                        help='a single checkpoint file instead of RUN_DIR/epoch_N.pth; '
                        'saved as epoch_N with N = the first of --epochs')
    parser.add_argument('--out', help='default: RUN_DIR/predictions')
    parser.add_argument('--overwrite', action='store_true')
    parser.add_argument('--cfg-options', nargs='+', action=DictAction)
    args = parser.parse_args()

    register_all_modules(init_default_scope=True)
    cfg = Config.fromfile(args.config)
    if args.cfg_options:
        cfg.merge_from_dict(args.cfg_options)
    cfg.test_dataloader.batch_size = 1
    out_root = args.out or osp.join(args.run_dir, 'predictions')
    epochs = parse_epochs(args.epochs)
    if args.checkpoint:
        jobs = [(epochs[0], args.checkpoint)]
    else:
        jobs = [(e, osp.join(args.run_dir, f'epoch_{e}.pth')) for e in epochs]
    missing_files = [p for _, p in jobs if not osp.isfile(p)]
    if missing_files:
        raise FileNotFoundError(', '.join(missing_files))

    model = MODELS.build(cfg.model).cuda().eval()
    loader = Runner.build_dataloader(cfg.test_dataloader)
    for epoch, path in jobs:
        out_dir = osp.join(out_root, f'epoch_{epoch}')
        if osp.isdir(out_dir) and os.listdir(out_dir) and not args.overwrite:
            print(f'{out_dir} exists, skipped')
            continue
        os.makedirs(out_dir, exist_ok=True)
        missing, unexpected = load_weights(model, path)
        if missing:
            raise KeyError(f'{path}: {len(missing)} parameters missing, e.g. {missing[:3]}')
        if unexpected:
            print(f'{path}: {len(unexpected)} unused parameters, e.g. {unexpected[:3]}')
        start = time.time()
        n_det = 0
        with torch.no_grad():
            for i, batch in enumerate(loader):
                sample = model.test_step(batch)[0]
                n_det += len(sample.pred_instances_3d.scores_3d)
                dump([to_saved_sample(sample)], osp.join(out_dir, f'{i}.pkl'))
        print(f'epoch {epoch}: {i + 1} frames, {n_det} detections, '
              f'{time.time() - start:.0f} s -> {out_dir}')


if __name__ == '__main__':
    main()
