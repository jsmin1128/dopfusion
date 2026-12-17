"""Section IV-C: IoU of each proposal with the ground truth before and after the second stage."""
import argparse
import os.path as osp
import sys

import numpy as np
import torch
from mmengine.config import Config
from mmengine.runner import Runner

sys.path.insert(0, osp.join(osp.dirname(osp.dirname(osp.abspath(__file__))), 'evaluation'))
from predict_checkpoints import load_weights  # noqa: E402

from mmdet3d.registry import MODELS  # noqa: E402
from mmdet3d.structures import LiDARInstance3DBoxes  # noqa: E402
from mmdet3d.utils import register_all_modules  # noqa: E402

CLASSES = ('Pedestrian', 'Cyclist', 'Car')


def iou3d(a, b):
    return LiDARInstance3DBoxes.overlaps(
        LiDARInstance3DBoxes(torch.as_tensor(a[:, :7], dtype=torch.float32)),
        LiDARInstance3DBoxes(torch.as_tensor(b[:, :7], dtype=torch.float32)), mode='iou').numpy()


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--config', default='configs/dopfusion/dopfusion_vod.py')
    parser.add_argument('--checkpoint', default='work_dirs/dopfusion_vod_run1/epoch_40.pth')
    args = parser.parse_args()
    register_all_modules(init_default_scope=True)

    cfg = Config.fromfile(args.config)
    cfg.test_dataloader.batch_size = 1
    model = MODELS.build(cfg.model)
    missing, _ = load_weights(model, args.checkpoint)
    assert not missing, missing[:3]
    model = model.cuda().eval()
    head = model.stage2_head
    thresholds = head.pos_iou_thr
    captured = []
    decode = head.decode

    def capture(boxes, deltas):
        out = decode(boxes, deltas)
        captured.append((boxes.detach().float().cpu().numpy(), out.detach().float().cpu().numpy()))
        return out

    # Proposals at the input and output of the box decoder, ahead of NMS. A pair is a ground-truth
    # box and a proposal whose IoU before refinement reaches the assignment threshold of its
    # class (Section III-C).
    head.decode = capture
    pairs = {c: [] for c in CLASSES}
    with torch.no_grad():
        for batch in Runner.build_dataloader(cfg.test_dataloader):
            captured.clear()
            sample = model.test_step(batch)[0]
            if not captured:
                continue
            before_boxes, after_boxes = captured[0]
            gt_boxes = sample.eval_ann_info['gt_bboxes_3d'].tensor.numpy()
            gt_labels = np.asarray(sample.eval_ann_info['gt_bboxes_labels'])
            if not len(gt_boxes) or not len(before_boxes):
                continue
            before, after = iou3d(gt_boxes, before_boxes), iou3d(gt_boxes, after_boxes)
            for g, c in enumerate(gt_labels):
                if 0 <= c < len(CLASSES):
                    for j in np.where(before[g] >= thresholds[c])[0]:
                        pairs[CLASSES[c]].append((before[g, j], after[g, j]))
    head.decode = decode

    print(f'{"":12s}{"pairs":>8s}{"before":>9s}{"after":>9s}{"gain":>9s}{"improved":>10s}')
    rows = {c: np.array(v) for c, v in pairs.items()}
    rows['all'] = np.concatenate(list(rows.values()))
    for name, v in rows.items():
        b, a = v[:, 0], v[:, 1]
        print(f'{name:12s}{len(v):8d}{b.mean():9.3f}{a.mean():9.3f}{a.mean() - b.mean():+9.3f}'
              f'{100 * (a > b).mean():9.1f}%')


if __name__ == '__main__':
    main()
