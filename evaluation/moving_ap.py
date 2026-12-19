"""Moving AP (Section IV-A, Table 4) from the records of match_detections.py.

It is computed over the entire annotated area (EAA, reported in Table 4) and the driving
corridor area (DCA).
"""
import argparse
from collections import defaultdict

import numpy as np

CLASSES = ('Pedestrian', 'Cyclist', 'Car')
IOU_THR = {'Pedestrian': 0.25, 'Cyclist': 0.25, 'Car': 0.5}
MIN_HEIGHT = 40.0  # px, official VoD evaluation
# Driving corridor in camera coordinates (m), official VoD evaluation.
CORRIDOR = dict(left=-4.0, right=4.0, max_distance=25.0)
TARGETS = {'moving': 1, 'static': 0, 'all': None}


def in_corridor(cam_loc):
    x, z = cam_loc[0], cam_loc[2]
    return CORRIDOR['left'] <= x <= CORRIDOR['right'] and z <= CORRIDOR['max_distance']


def ap11(records, n_gt):
    """11-point interpolated AP of (score, is_tp) records."""
    return _interpolated_ap(records, n_gt, np.arange(0.0, 1.1, 0.1))


def ap40(records, n_gt):
    """40-point AP, recall points i/40 for i = 1..40."""
    return _interpolated_ap(records, n_gt, [i / 40.0 for i in range(1, 41)])


def _interpolated_ap(records, n_gt, points):
    if n_gt == 0 or not records:
        return 0.0
    ranked = sorted(records, key=lambda x: -x[0])
    tp = np.array([r[1] for r in ranked], float)
    tpc = np.cumsum(tp)
    fpc = np.cumsum(1 - tp)
    recall = tpc / n_gt
    precision = tpc / (tpc + fpc + 1e-9)
    return float(sum(precision[recall >= t].max() if (recall >= t).any() else 0.0
                     for t in points) / len(points))


def label_of(gt, clean=False, theta=None):
    """Motion label, optionally relabeled with the moving threshold ``theta`` (static stays 0.2 m/s)."""
    y = gt['y']
    if theta is not None:
        s = gt['speed']
        y = -1 if s is None else (1 if s >= theta else 0 if s <= 0.2 else -1)
    if clean and not gt['clean']:
        y = -1
    return y


# Positives are ground-truth boxes with the target label. Other ground truth is "don't care": a
# detection assigned to it, or overlapping it at the class IoU threshold, is neither a true nor a
# false positive. The ignore rules of the official VoD evaluation (2D box height, corridor for DCA)
# apply to detections and ground truth alike.
def frame_records(frame, region='EAA', target=1, clean=False, theta=None):
    """Per class: (score, is_tp, clip, track) records and the number of positives."""
    out = {c: dict(records=[], n_gt=0, tracks=[]) for c in CLASSES}
    positive = []
    for g in frame['gts']:
        y = label_of(g, clean, theta)
        ignored = not np.isnan(g['h2d']) and g['h2d'] <= MIN_HEIGHT
        if region == 'DCA' and (np.isnan(g['cam_loc'][0]) or not in_corridor(g['cam_loc'])):
            ignored = True
        pos = (target is None or y == target) and not ignored
        positive.append(pos)
        if pos:
            out[g['cls']]['n_gt'] += 1
            out[g['cls']]['tracks'].append((g['clip'], g['track']))
    for d in frame['dets']:
        c = d['cls']
        if not np.isnan(d['h2d']) and d['h2d'] < MIN_HEIGHT:
            continue
        if region == 'DCA' and (np.isnan(d['cam_loc'][0]) or not in_corridor(d['cam_loc'])):
            continue
        g = d['gt']
        if g >= 0:
            if positive[g]:
                gt = frame['gts'][g]
                out[c]['records'].append((d['score'], 1, gt['clip'], gt['track']))
            continue
        overlap = max([iou for k, iou in d['iou_row'].items() if not positive[k]],
                      default=0.0)
        if overlap < IOU_THR[c]:
            out[c]['records'].append((d['score'], 0, None, None))
    return out


def per_frame(frames, region, target=1, clean=False, theta=None):
    return [frame_records(f, region, target, clean, theta) for f in frames]


def ap_of(frs, index=None):
    """AP11 and AP40 per class and their mean over the frames ``index`` (with repeats)."""
    index = range(len(frs)) if index is None else index
    out11, out40 = {}, {}
    for c in CLASSES:
        recs, n_gt = [], 0
        for i in index:
            recs += [(r[0], r[1]) for r in frs[i][c]['records']]
            n_gt += frs[i][c]['n_gt']
        out11[c] = 100 * ap11(recs, n_gt)
        out40[c] = 100 * ap40(recs, n_gt)
    out11['mAP'] = float(np.mean([out11[c] for c in CLASSES]))
    out40['mAP'] = float(np.mean([out40[c] for c in CLASSES]))
    return out11, out40


def evaluate(frames, target=1, clean=False, theta=None):
    """{'EAA'|'DCA': {'AP11': {...}, 'AP40': {...}, 'n_gt': {...}, 'n_tracks': {...}}}."""
    out = {}
    for region in ('EAA', 'DCA'):
        frs = per_frame(frames, region, target, clean, theta)
        a11, a40 = ap_of(frs)
        out[region] = dict(
            AP11=a11, AP40=a40,
            n_gt={c: sum(f[c]['n_gt'] for f in frs) for c in CLASSES},
            n_tracks={c: len({t for f in frs for t in f[c]['tracks']}) for c in CLASSES})
    return out


def blocks(frames, length):
    """Non-overlapping blocks of ``length`` consecutive frames within each clip."""
    out, cur, prev = [], [], None
    for i, f in enumerate(frames):
        if f['clip'] != prev and cur:
            out.append(cur)
            cur = []
        prev = f['clip']
        cur.append(i)
        if len(cur) == length:
            out.append(cur)
            cur = []
    if cur:
        out.append(cur)
    return out


def paired_block_bootstrap(frames_a, frames_b, length, region='EAA', n_boot=2000, seed=0):
    """Distribution of AP(a) - AP(b) when blocks of frames are resampled with replacement.

    Both models are resampled with the same blocks. Returns {'AP11'|'AP40': {key: samples}}.
    """
    assert [f['frame'] for f in frames_a] == [f['frame'] for f in frames_b]
    fa = per_frame(frames_a, region)
    fb = per_frame(frames_b, region)
    blk = blocks(frames_a, length)
    rng = np.random.default_rng(seed)
    diffs = {'AP11': defaultdict(list), 'AP40': defaultdict(list)}
    for _ in range(n_boot):
        idx = np.concatenate([blk[j] for j in rng.integers(0, len(blk), size=len(blk))])
        a11, a40 = ap_of(fa, idx)
        b11, b40 = ap_of(fb, idx)
        for k in a11:
            diffs['AP11'][k].append(a11[k] - b11[k])
            diffs['AP40'][k].append(a40[k] - b40[k])
    return diffs


def autocorrelation(x, clips, kmax):
    """Lag-k autocorrelation from pairs within the same clip."""
    x = np.asarray(x, float)
    clips = np.asarray(clips)
    m, v = x.mean(), ((x - x.mean())**2).mean()
    rho = []
    for k in range(1, kmax + 1):
        ok = clips[k:] == clips[:-k]
        rho.append(float(((x[k:] - m) * (x[:-k] - m))[ok].sum() / (len(x) * v))
                   if ok.any() else 0.0)
    return rho


def block_length(series, clips, kmax=400):
    """tau = 1 + 2 * sum of the autocorrelations up to the first non-positive one, and the
    block length L = the smallest of 5, 10, 20 that is at least tau, else 40 (Section IV-D)."""
    rho = autocorrelation(series, clips, kmax)
    k = next((i for i, r in enumerate(rho) if r <= 0), len(rho))
    tau = 1 + 2 * sum(rho[:k])
    return tau, next((c for c in (5, 10, 20) if c >= tau), 40)


def tp_minus_fp(frames, region='EAA'):
    """Per frame: true minus false positives over the three classes."""
    return np.array([sum(r[1] * 2 - 1 for c in CLASSES for r in fr[c]['records'])
                     for fr in per_frame(frames, region)], float)


def interval(samples):
    return float(np.percentile(samples, 2.5)), float(np.percentile(samples, 97.5))


def print_result(name, res):
    a11, a40 = res['EAA']['AP11'], res['EAA']['AP40']
    print(f'{name}: AP11 (AP40) ' + '  '.join(
        f'{c} {a11[c]:.2f} ({a40[c]:.2f})' for c in CLASSES + ('mAP', )))


def main():
    from match_detections import load_records
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('predictions', nargs='+', help='folders of per-frame predictions')
    parser.add_argument('--labels', default='data/vod_motion_labels')
    parser.add_argument('--target', choices=list(TARGETS), default='moving',
                        help='positive ground truth: moving (Moving AP), static, or all')
    parser.add_argument('--clean', action='store_true', help='clean subset of Section IV-E')
    parser.add_argument('--theta', type=float, help='moving-label threshold in m/s')
    parser.add_argument('--paired-with', help='predictions of a second model for the '
                        'paired block bootstrap of the first against it')
    parser.add_argument('--block-length', type=int, help='default: from the tau rule')
    parser.add_argument('--n-boot', type=int, default=2000)
    args = parser.parse_args()
    from mmdet3d.utils import register_all_modules
    register_all_modules(init_default_scope=True)
    for pred_dir in args.predictions:
        frames = load_records(pred_dir, args.labels)
        print_result(pred_dir, evaluate(frames, TARGETS[args.target], args.clean, args.theta))
    if args.paired_with:
        a = load_records(args.predictions[0], args.labels)
        b = load_records(args.paired_with, args.labels)
        print_result(args.paired_with, evaluate(b, TARGETS[args.target], args.clean,
                                                args.theta))
        tau, length = block_length(tp_minus_fp(a) - tp_minus_fp(b), [f['clip'] for f in a])
        length = args.block_length or length
        print(f'tau {tau:.1f}, block length {length}, {len(blocks(a, length))} blocks')
        diffs = paired_block_bootstrap(a, b, length, n_boot=args.n_boot)
        obs = {k: evaluate(a)['EAA'][k] for k in ('AP11', 'AP40')}
        ref = {k: evaluate(b)['EAA'][k] for k in ('AP11', 'AP40')}
        for k in ('AP11', 'AP40'):
            for c in CLASSES + ('mAP', ):
                lo, hi = interval(diffs[k][c])
                print(f'  EAA {k} {c}: difference {obs[k][c] - ref[k][c]:+.2f}, '
                      f'95% interval [{lo:+.2f}, {hi:+.2f}]')


if __name__ == '__main__':
    main()
