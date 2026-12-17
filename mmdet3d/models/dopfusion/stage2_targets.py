"""Training candidates and targets of the second stage (Section III-C)."""
import torch
from torch import Tensor

from mmdet3d.structures import LiDARInstance3DBoxes


def assign_proposals(boxes: Tensor, labels: Tensor, gt_boxes: Tensor,
                     gt_labels: Tensor, pos_iou_thr) -> Tensor:
    """Index of the assigned ground-truth box per candidate, -1 if none.

    A candidate is positive if its 3D IoU with a ground-truth box of its own
    class reaches the threshold of that class in ``pos_iou_thr``.
    """
    target = torch.full((boxes.shape[0], ), -1, dtype=torch.long,
                        device=boxes.device)
    if boxes.shape[0] == 0 or gt_boxes.shape[0] == 0:
        return target
    ious = LiDARInstance3DBoxes.overlaps(
        LiDARInstance3DBoxes(gt_boxes[:, :7]),
        LiDARInstance3DBoxes(boxes[:, :7]), mode='iou')  # (G, N)
    ious = ious * (gt_labels[:, None] == labels[None, :]).float()
    best, arg = ious.max(dim=0)
    pos_thr = best.new_tensor(pos_iou_thr)[labels.long().clamp(
        0, len(pos_iou_thr) - 1)]
    positive = best >= pos_thr
    target[positive] = arg[positive]
    return target


def jitter_gt(gt_boxes: Tensor, gt_labels: Tensor, num_jitter: int = 3,
              jitter_xy: float = 0.4, jitter_log_size: float = 0.08,
              jitter_yaw: float = 0.15, score_max: float = 0.95):
    """One exact and ``num_jitter`` perturbed copies of every ground-truth box.

    The noise is Gaussian with the given standard deviations (m, log-size,
    rad). Scores are random so that the head cannot recognise the copies by
    score. Returns boxes (J, 7), labels (J,), scores (J,) and source indices (J,).
    """
    num_gt = gt_boxes.shape[0]
    dev = gt_boxes.device
    if num_gt == 0:
        return (gt_boxes.new_zeros((0, 7)), gt_labels.new_zeros((0, )),
                gt_boxes.new_zeros((0, )), gt_labels.new_zeros((0, )))
    reps = 1 + num_jitter
    boxes = gt_boxes[:, :7].repeat_interleave(reps, dim=0).clone()
    labels = gt_labels.repeat_interleave(reps)
    source = torch.arange(num_gt, device=dev).repeat_interleave(reps)
    jittered = (torch.arange(boxes.shape[0], device=dev) % reps) != 0
    n = int(jittered.sum())
    boxes[jittered, 0:2] += torch.randn(n, 2, device=dev) * jitter_xy
    boxes[jittered, 6] += torch.randn(n, device=dev) * jitter_yaw
    boxes[jittered, 3:6] *= torch.exp(
        torch.randn(n, 3, device=dev) * jitter_log_size)
    scores = torch.rand(boxes.shape[0], device=dev) * (score_max - 0.05) + 0.05
    return boxes, labels, scores, source


def sample_positives(target: Tensor, num: int = 24) -> Tensor:
    """Indices of at most ``num`` randomly chosen positive candidates."""
    positive = torch.where(target >= 0)[0]
    if len(positive) > num:
        perm = torch.randperm(len(positive), device='cpu').to(target.device)
        positive = positive[perm[:num]]
    return positive
