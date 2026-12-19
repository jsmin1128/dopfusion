"""Match saved VoD detections to the ground truth and attach the derived motion labels (Section IV-A).
The records are the input of moving_ap.py and velocity_motion_state.py."""
import argparse
import csv
import os.path as osp
import pickle
from pathlib import Path

import numpy as np
import torch
from mmengine import load

from mmdet3d.models.dopfusion.motion_label_transforms import (CLASSES, SPEED_CAP,
                                                              associate)
from mmdet3d.structures import LiDARInstance3DBoxes

SCORE_THR = 0.1
IOU_THR = {'Pedestrian': 0.25, 'Cyclist': 0.25, 'Car': 0.5}
MATCH_THR = 1.0  # m, label annotation to ground-truth box center
# Clean subset (Section IV-E): a full 11-observation window and a track
# median speed on the same side of the label thresholds (m/s).
CLEAN_N_OBS = 11
THETA_MOVING, THETA_STATIC = 0.5, 0.2


class OfficialFilter:
    """Validity of detections and the 2D ground truth, from the VoD evaluation code."""

    def __init__(self, ann_file):
        from mmdet3d.evaluation.metrics.vod_metric import VODMetric
        self.metric = VODMetric(ann_file=ann_file)
        self.metric.dataset_meta = {'classes': list(CLASSES)}
        raw = load(ann_file)
        # The training infos also hold objects outside the three classes, which
        # the conversion cannot map.
        for info in raw['data_list']:
            info['instances'] = [x for x in info.get('instances', [])
                                 if 0 <= int(x.get('bbox_label_3d', -1)) < len(CLASSES)]
        self.data_infos = self.metric.convert_annos_to_kitti_annos(raw)
        self.cam_key = self.metric.default_cam_key

    def info_for(self, sample):
        info = self.data_infos[int(sample.metainfo['sample_idx'])]
        assert (Path(info['lidar_points']['lidar_path']).stem
                == Path(sample.metainfo['lidar_path']).stem)
        return info

    def detections(self, sample):
        """Valid mask, 2D box height (px) and camera-frame location of every detection."""
        pred = sample.pred_instances_3d
        n = len(pred.scores_3d)
        valid = np.zeros(n, bool)
        h2d = np.full(n, np.nan)
        cam = np.full((n, 3), np.nan)
        if n == 0:
            return valid, h2d, cam
        box_dict = dict(bboxes_3d=LiDARInstance3DBoxes(pred.bboxes_3d.tensor.clone()),
                        scores_3d=pred.scores_3d.clone(), labels_3d=pred.labels_3d.clone())
        res = self.metric.convert_valid_bboxes(box_dict, self.info_for(sample))
        xyz = pred.bboxes_3d.tensor.numpy()[:, :3]
        scores = pred.scores_3d.numpy()
        for b, s, bbox, bcam in zip(res['box3d_lidar'], res['scores'], res['bbox'],
                                    res['box3d_camera']):
            cand = np.where((np.abs(xyz - b[:3]).max(1) < 1e-4)
                            & (np.abs(scores - s) < 1e-6) & ~valid)[0]
            valid[cand[0]] = True
            h2d[cand[0]] = float(bbox[3] - bbox[1])
            cam[cand[0]] = np.asarray(bcam[:3], float)
        assert valid.sum() == len(res['scores'])
        return valid, h2d, cam

    def ground_truth(self, sample, gt_boxes):
        """2D box height (px) and camera-frame location of the ground-truth boxes."""
        info = self.info_for(sample)
        annos = info['kitti_annos']
        m = len(gt_boxes)
        h2d = np.full(m, np.nan)
        cam = np.full((m, 3), np.nan)
        if m == 0 or len(annos['name']) == 0:
            return h2d, cam
        lidar2cam = np.array(info['images'][self.cam_key]['lidar2cam'], float)
        centers = (np.concatenate([gt_boxes[:, :3], np.ones((m, 1))], 1) @ lidar2cam.T)[:, :3]
        loc = np.asarray(annos['location'], float).reshape(-1, 3)
        bbox = np.asarray(annos['bbox'], float).reshape(-1, 4)
        dist = np.linalg.norm(centers[:, None] - loc[None], axis=2)
        j = dist.argmin(1)
        assert dist.min(1).max() < 1e-3 and len(set(j.tolist())) == m
        h2d[:] = bbox[j, 3] - bbox[j, 1]
        cam[:] = loc[j]
        return h2d, cam


class MotionLabels:
    """Derived labels written by motion_labels/generate_labels.py."""

    def __init__(self, label_dir):
        self.frames_dir = Path(label_dir) / 'frames'
        self.track_median = {}
        with open(Path(label_dir) / 'tracks.csv') as f:
            for t in csv.DictReader(f):
                self.track_median[(t['clip'], int(t['track_id']), t['class'])] = (
                    float(t['speed_median']) if t['speed_median'] else None)

    def attach(self, frame_id, gt_boxes, gt_cls):
        with open(self.frames_dir / f'{frame_id}.pkl', 'rb') as f:
            d = pickle.load(f)
        annos = [] if d['frame_masked'] else d['annotations']
        xy = np.array([a['center_radar'][:2] for a in annos]).reshape(-1, 2)
        j = associate(gt_boxes[:, :2], gt_cls, xy, [a['class_name'] for a in annos],
                      MATCH_THR)
        gts = []
        for g in range(len(gt_boxes)):
            rec = dict(cls=gt_cls[g], matched=bool(j[g] >= 0), y=-1, v_gt=None,
                       speed=None, clean=False, cap_ok=True, track=None, clip=d['clip'])
            if j[g] >= 0:
                a = annos[j[g]]
                rec['track'] = int(a['track_id'])
                if a['v_valid']:
                    y = int(a['y_motion'])
                    med = self.track_median.get((d['clip'], rec['track'], a['class_name']))
                    rec.update(
                        y=y, v_gt=np.array(a['v_radar'], float), speed=float(a['speed']),
                        cap_ok=bool(a['speed'] <= SPEED_CAP[a['class_name']]),
                        clean=bool(a['n_obs'] == CLEAN_N_OBS and med is not None
                                   and ((y == 1 and med >= THETA_MOVING)
                                        or (y == 0 and med <= THETA_STATIC))))
            gts.append(rec)
        return gts, d


def iou3d(a, b):
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)))
    a = LiDARInstance3DBoxes(torch.tensor(np.asarray(a)[:, :7], dtype=torch.float32))
    b = LiDARInstance3DBoxes(torch.tensor(np.asarray(b)[:, :7], dtype=torch.float32))
    return LiDARInstance3DBoxes.overlaps(a, b, mode='iou').numpy()


def match_frame(sample, filt, labels):
    """Match the detections of one frame to its ground truth.

    Detections that pass the filter of the official evaluation code (image projection and
    point-cloud range) with a score of at least SCORE_THR are assigned greedily by score,
    one to one, to ground truth of their class at IOU_THR. Each ground-truth box takes the
    label of the annotation of its class within MATCH_THR.
    """
    fid = Path(sample.metainfo['lidar_path']).stem
    pred = sample.pred_instances_3d
    boxes = pred.bboxes_3d.tensor.numpy()[:, :7].astype(np.float64)
    scores = pred.scores_3d.numpy().astype(np.float64)
    det_labels = pred.labels_3d.numpy().astype(int)
    n = len(scores)
    moving = (np.asarray(pred.moving_scores, np.float64).reshape(n)
              if 'moving_scores' in pred.keys() and n else np.full(n, np.nan))
    velocity = (np.asarray(pred.velocities, np.float64).reshape(n, -1)[:, :2]
                if 'velocities' in pred.keys() and n else np.full((n, 2), np.nan))
    valid, det_h2d, det_cam = filt.detections(sample)
    kept = valid & (scores >= SCORE_THR)

    gt_boxes = sample.gt_instances_3d.bboxes_3d.tensor.numpy()[:, :7].astype(np.float64)
    gt_labels = np.asarray(sample.gt_instances_3d.labels_3d, int)
    known = (gt_labels >= 0) & (gt_labels < len(CLASSES))
    gt_boxes, gt_labels = gt_boxes[known], gt_labels[known]
    gts, d = labels.attach(fid, gt_boxes, [CLASSES[c] for c in gt_labels])
    gt_h2d, gt_cam = filt.ground_truth(sample, gt_boxes)

    det_gt = np.full(n, -1)
    det_iou = np.zeros(n)
    gt_det = np.full(len(gt_boxes), -1)
    iou_rows = [dict() for _ in range(n)]
    for ci, name in enumerate(CLASSES):
        di = np.where(kept & (det_labels == ci))[0]
        gi = np.where(gt_labels == ci)[0]
        if len(di) == 0:
            continue
        iou = iou3d(boxes[di], gt_boxes[gi]) if len(gi) else np.zeros((len(di), 0))
        for r in range(len(di)):
            iou_rows[di[r]] = {int(gi[q]): float(iou[r, q]) for q in range(len(gi))
                               if iou[r, q] > 0}
        if len(gi) == 0:
            continue
        for r in np.argsort(-scores[di], kind='stable'):
            row = iou[r].copy()
            row[gt_det[gi] >= 0] = -1.0
            k = int(row.argmax())
            if row[k] >= IOU_THR[name]:
                det_gt[di[r]] = gi[k]
                det_iou[di[r]] = float(iou[r, k])
                gt_det[gi[k]] = di[r]

    dets = [dict(idx=int(i), cls=CLASSES[det_labels[i]], score=float(scores[i]),
                 box=boxes[i], gt=int(det_gt[i]), iou=float(det_iou[i]),
                 iou_row=iou_rows[i], h2d=float(det_h2d[i]), cam_loc=det_cam[i],
                 velocity=velocity[i], moving_score=float(moving[i]))
            for i in np.where(kept)[0]]
    for g, rec in enumerate(gts):
        rec.update(idx=g, box=gt_boxes[g], det=int(gt_det[g]), h2d=float(gt_h2d[g]),
                   cam_loc=gt_cam[g])
    counts = {c: dict(raw=int((det_labels == ci).sum()),
                      valid=int((valid & (det_labels == ci)).sum()),
                      kept=int((kept & (det_labels == ci)).sum()))
              for ci, c in enumerate(CLASSES)}
    return dict(frame=fid, clip=d['clip'], frame_masked=bool(d['frame_masked']),
                counts=counts, gts=gts, dets=dets)


def match_dir(pred_dir, label_dir, ann_file):
    filt = OfficialFilter(ann_file)
    labels = MotionLabels(label_dir)
    files = sorted(Path(pred_dir).glob('*.pkl'), key=lambda p: int(p.stem))
    if not files:
        raise FileNotFoundError(f'no predictions in {pred_dir}')
    frames = []
    for path in files:
        with open(path, 'rb') as f:
            frames.append(match_frame(pickle.load(f)[0], filt, labels))
    return frames


def load_records(pred_dir, label_dir='data/vod_motion_labels',
                 ann_file='data/vod/kitti_infos_val.pkl', recompute=False):
    """Records of PRED_DIR, cached as PRED_DIR.records.pkl."""
    cache = str(pred_dir).rstrip('/') + '.records.pkl'
    if osp.isfile(cache) and not recompute:
        with open(cache, 'rb') as f:
            return pickle.load(f)
    frames = match_dir(pred_dir, label_dir, ann_file)
    with open(cache, 'wb') as f:
        pickle.dump(frames, f, protocol=4)
    return frames


def summary(frames):
    n = {k: sum(f['counts'][c][k] for f in frames for c in CLASSES)
         for k in ('raw', 'valid', 'kept')}
    gts = [g for f in frames for g in f['gts']]
    unmatched = sum(1 for f in frames if not f['frame_masked']
                    for g in f['gts'] if not g['matched'])
    lines = [f'{len(frames)} frames; detections {n["raw"]}, after the official filter '
             f'{n["valid"]}, with score >= {SCORE_THR} {n["kept"]}',
             f'ground-truth boxes {len(gts)}, without a label annotation {unmatched}']
    for c in CLASSES:
        g = [x for x in gts if x['cls'] == c]
        lines.append(f'  {c}: moving {sum(x["y"] == 1 for x in g)}, static '
                     f'{sum(x["y"] == 0 for x in g)}, no label {sum(x["y"] == -1 for x in g)}, '
                     f'above the speed cap {sum(not x["cap_ok"] for x in g)}')
    return '\n'.join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('predictions', nargs='+', help='folders of per-frame predictions')
    parser.add_argument('--labels', default='data/vod_motion_labels')
    parser.add_argument('--ann-file', default='data/vod/kitti_infos_val.pkl',
                        help='kitti_infos_train.pkl for detections on the training split')
    parser.add_argument('--recompute', action='store_true')
    args = parser.parse_args()
    from mmdet3d.utils import register_all_modules
    register_all_modules(init_default_scope=True)
    for pred_dir in args.predictions:
        frames = load_records(pred_dir, args.labels, args.ann_file, args.recompute)
        print(pred_dir.rstrip('/') + '.records.pkl')
        print(summary(frames))


if __name__ == '__main__':
    main()
