"""Save the predictions of one checkpoint with the refinement features of every detection.

Each detection keeps its trunk features g and its physical prior vector (Section III-B). The
output is the input of velocity_motion_state.py.
"""
import argparse
import os
import os.path as osp
import pickle
import time
from pathlib import Path

import numpy as np
import torch
from mmengine import dump
from mmengine.config import Config, DictAction
from mmengine.runner import Runner

from mmdet3d.registry import MODELS
from mmdet3d.utils import register_all_modules
from predict_checkpoints import load_weights, to_saved_sample

ANN_FILES = {'val': 'kitti_infos_val.pkl', 'train': 'kitti_infos_train.pkl'}


def capture(head):
    """Record the candidate features and refined boxes computed inside ``head.predict``."""
    store = {}
    encode, decode = head.encode_candidates, head.decode

    def encode_candidates(*args, **kwargs):
        feats, p90, phys, member = encode(*args, **kwargs)
        store['feats'] = feats.cpu().numpy().astype(np.float32)
        store['phys'] = phys.cpu().numpy().astype(np.float32)
        return feats, p90, phys, member

    def decode_(boxes, deltas):
        refined = decode(boxes, deltas)
        store['refined'] = refined.cpu().numpy()
        return refined

    head.encode_candidates = encode_candidates
    head.decode = decode_
    return store


def align(store, boxes):
    """Index of each output box among the candidates (outputs are refined candidates)."""
    keep = []
    for b in boxes:
        cand = [i for i in np.where(np.all(store['refined'] == b[None], axis=1))[0]
                if i not in keep]
        assert cand, 'output box not found among the refined candidates'
        keep.append(cand[0])
    return np.array(keep, dtype=np.int64)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('config')
    parser.add_argument('checkpoint')
    parser.add_argument('out', help='output folder')
    parser.add_argument('--split', choices=list(ANN_FILES), default='val')
    parser.add_argument('--cfg-options', nargs='+', action=DictAction)
    args = parser.parse_args()

    register_all_modules(init_default_scope=True)
    cfg = Config.fromfile(args.config)
    if args.cfg_options:
        cfg.merge_from_dict(args.cfg_options)
    cfg.test_dataloader.batch_size = 1
    cfg.test_dataloader.dataset.ann_file = ANN_FILES[args.split]
    model = MODELS.build(cfg.model).cuda().eval()
    missing, unexpected = load_weights(model, args.checkpoint)
    if missing:
        raise KeyError(f'{len(missing)} parameters missing, e.g. {missing[:3]}')
    if unexpected:
        print(f'{len(unexpected)} unused parameters, e.g. {unexpected[:3]}')
    store = capture(model.stage2_head)
    pred_dir = osp.join(args.out, args.split)
    os.makedirs(pred_dir, exist_ok=True)
    loader = Runner.build_dataloader(cfg.test_dataloader)

    frames = []
    start = time.time()
    with torch.no_grad():
        for i, batch in enumerate(loader):
            store.clear()
            sample = model.test_step(batch)[0]
            pred = sample.pred_instances_3d
            boxes = pred.bboxes_3d.tensor.cpu().numpy()[:, :7]
            if len(boxes):
                keep = align(store, boxes)
                feats, phys = store['feats'][keep], store['phys'][keep]
            else:
                feats = np.zeros((0, model.stage2_head.reg_fc.in_features), np.float32)
                phys = np.zeros((0, 17), np.float32)
            frames.append(dict(frame=Path(sample.metainfo['lidar_path']).stem,
                               feats=feats, phys=phys, boxes=boxes.astype(np.float32),
                               scores=pred.scores_3d.cpu().numpy().astype(np.float32),
                               labels=pred.labels_3d.cpu().numpy().astype(np.int64)))
            dump([to_saved_sample(sample)], osp.join(pred_dir, f'{i}.pkl'))
    with open(pred_dir + '.features.pkl', 'wb') as f:
        pickle.dump(frames, f, protocol=4)
    print(f'{len(frames)} frames, {sum(len(f["scores"]) for f in frames)} detections, '
          f'{time.time() - start:.0f} s -> {pred_dir}.features.pkl')


if __name__ == '__main__':
    main()
