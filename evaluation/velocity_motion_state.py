"""Per-object radial velocity and motion state on VoD (Table 5, Section IV-E).
The heads of Section III-D are fitted on the training split and evaluated on the validation split."""
import argparse
import os.path as osp
import pickle
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import average_precision_score, roc_auc_score

from match_detections import load_records
from moving_ap import block_length

CLASSES = ('Pedestrian', 'Cyclist', 'Car')
# The val split holds only eight static cyclists, so motion-state AUCs use cars and pedestrians.
AUC_CLASSES = ('Car', 'Pedestrian')
POINT_RANGE = (0, -25.6, -3, 51.2, 25.6, 2)  # m, radar frame, as in the configs
MEMBER_SCALE = 1.2  # box enlargement for membership, as in the Stage 2 head
READOUT_PCT = 75  # Eq. (7)
MOTION_PCT = 90  # p90 statistic
MIN_SPEED = 1.0  # m/s, objects whose derived velocity is informative (Table 5)
SEED = 0
N_BOOT = 2000


def load_points(radar_dir, frame):
    """Radar points of one frame inside POINT_RANGE."""
    pts = np.fromfile(osp.join(radar_dir, f'{frame}.bin'), dtype=np.float32).reshape(-1, 7)
    r = POINT_RANGE
    keep = ((pts[:, 0] >= r[0]) & (pts[:, 0] <= r[3]) & (pts[:, 1] >= r[1])
            & (pts[:, 1] <= r[4]) & (pts[:, 2] >= r[2]) & (pts[:, 2] <= r[5]))
    return pts[keep]


def member_doppler(points, box):
    """Compensated radial velocity v_rc of the points inside the box enlarged by MEMBER_SCALE."""
    dx, dy = points[:, 0] - box[0], points[:, 1] - box[1]
    c, s = np.cos(box[6]), np.sin(box[6])
    lx, ly = dx * c + dy * s, -dx * s + dy * c
    inside = ((np.abs(lx) <= MEMBER_SCALE * box[3] / 2)
              & (np.abs(ly) <= MEMBER_SCALE * box[4] / 2))
    return points[inside, 5]


def at_percentile(v, pct):
    """Signed v_rc of the member at rank floor((n - 1) * pct / 100) by |v_rc|; 0 without members."""
    if len(v) == 0:
        return 0.0
    order = np.argsort(np.abs(v), kind='stable')
    return v[order[(len(v) - 1) * pct // 100]]


def line_of_sight(boxes):
    b = np.asarray(boxes, float)
    return b[:, :2] / np.linalg.norm(b[:, :2], axis=1, keepdims=True).clip(1e-6)


def box_statistics(frames, items, radar_dir):
    """Eq. (7) readout (N, 2) and p90 of |v_rc| (N,) on the boxes of ``items`` = [(frame index, box)]."""
    signed = np.zeros(len(items), np.float32)
    p90 = np.zeros(len(items), np.float32)
    by_frame = defaultdict(list)
    for k, (fi, _) in enumerate(items):
        by_frame[fi].append(k)
    for fi, ks in by_frame.items():
        points = load_points(radar_dir, frames[fi]['frame'])
        for k in ks:
            v = member_doppler(points, items[k][1])
            signed[k] = at_percentile(v, READOUT_PCT)
            p90[k] = abs(at_percentile(v, MOTION_PCT))
    readout = (signed[:, None] * line_of_sight([b for _, b in items])).astype(np.float32)
    return readout, p90


def samples(frames, radar_dir, features=None):
    """Detections assigned to a labeled ground-truth box, with their radar statistics."""
    feats = {f['frame']: f for f in features} if features is not None else None
    S = defaultdict(list)
    items = []
    for fi, f in enumerate(frames):
        for d in f['dets']:
            if d['gt'] < 0:
                continue
            g = f['gts'][d['gt']]
            if feats is not None:
                fe = feats[f['frame']]
                assert abs(fe['scores'][d['idx']] - d['score']) < 1e-5
                assert np.abs(fe['boxes'][d['idx']] - d['box']).max() < 1e-4
                S['feats'].append(fe['feats'][d['idx']])
                # p90 of the candidate box: component 3 of the physical prior vector.
                S['p90_candidate'].append(fe['phys'][d['idx'], 3])
            items.append((fi, d['box']))
            S['frame_i'].append(fi)
            S['frame'].append(f['frame'])
            S['cls'].append(d['cls'])
            S['y'].append(g['y'])
            S['box'].append(d['box'])
            S['v_gt'].append(g['v_gt'] if g['v_gt'] is not None else np.full(2, np.nan))
            S['speed'].append(g['speed'] if g['speed'] is not None else np.nan)
            S['cap_ok'].append(g['cap_ok'])
            S['clean'].append(g['clean'])
    S = {k: np.array(v) for k, v in S.items()}
    if feats is not None:
        S['feats'] = S['feats'].astype(np.float32)
        S['p90_candidate'] = S['p90_candidate'].astype(np.float32)
    S['readout'], S['p90'] = box_statistics(frames, items, radar_dir)
    S['frames'] = frames
    return S


def velocity_mask(S):
    """Moving objects within the speed cap whose derived speed is at least MIN_SPEED."""
    return ((S['y'] == 1) & S['cap_ok'] & ~np.isnan(S['speed']) & (S['speed'] >= MIN_SPEED))


# Post-hoc heads (Section III-D): Adam, learning rate 1e-2, weight decay 1e-2 on the residual,
# 300 full-batch epochs; the epoch, checked every 25, is chosen on 10% of the training frames
# held out.
class MotionHead(nn.Module):
    """Logit of Eq. (8): alpha * p90 + beta + f_mov(g); without the anchor, beta + f_mov(g).

    f_mov is linear by default; ``hidden`` adds ReLU layers (head capacity, Section IV-E).
    Its last layer starts at zero, so every head starts from beta (+ alpha * p90).
    """

    def __init__(self, dim=256, anchored=True, hidden=()):
        super().__init__()
        self.anchored = anchored
        self.alpha = nn.Parameter(torch.tensor(1.0 if anchored else 0.0))
        self.beta = nn.Parameter(torch.tensor(0.0))
        layers, d = [], dim
        for h in hidden:
            layers += [nn.Linear(d, h), nn.ReLU()]
            d = h
        last = nn.Linear(d, 1)
        nn.init.zeros_(last.weight)
        nn.init.zeros_(last.bias)
        self.res = nn.Sequential(*layers, last) if hidden else last

    def forward(self, g, p90):
        return ((self.alpha * p90 if self.anchored else 0.0) + self.beta
                + self.res(g).squeeze(-1))


class ResidualVelocityHead(nn.Module):
    """Readout of Eq. (7) plus a linear residual of the trunk features."""

    def __init__(self, dim=256):
        super().__init__()
        self.fc = nn.Linear(dim, 2)
        nn.init.zeros_(self.fc.weight)
        nn.init.zeros_(self.fc.bias)

    def forward(self, g, readout):
        return readout + self.fc(g)


def balanced_bce(logit, y):
    """Moving and static labels weigh equally."""
    bce = F.binary_cross_entropy_with_logits(logit, y, reduction='none')
    parts = [bce[m].mean() for m in (y > 0.5, y < 0.5) if m.any()]
    return sum(parts) / len(parts)


def holdout(frames):
    rng = np.random.RandomState(SEED)
    unique = np.unique(frames)
    held = set(rng.choice(unique, max(1, len(unique) // 10), replace=False))
    return np.array([f in held for f in frames])


def fit_motion_head(g, p90, y, frames, anchored, epochs=300, lr=1e-2, wd=1e-2, hidden=()):
    torch.manual_seed(SEED)
    head = MotionHead(g.shape[1], anchored, hidden)
    ho = holdout(frames)
    G, P, Y = torch.tensor(g), torch.tensor(p90), torch.tensor(y, dtype=torch.float32)

    def holdout_auc():
        with torch.no_grad():
            return roc_auc_score(y[ho], head(G[ho], P[ho]).numpy())

    opt = torch.optim.Adam([{'params': [head.alpha, head.beta]},
                            {'params': head.res.parameters(), 'weight_decay': wd}], lr=lr)
    best = (holdout_auc(), {k: v.clone() for k, v in head.state_dict().items()})
    for epoch in range(epochs):
        opt.zero_grad()
        balanced_bce(head(G[~ho], P[~ho]), Y[~ho]).backward()
        opt.step()
        if (epoch + 1) % 25 == 0:
            auc = holdout_auc()
            if auc > best[0]:
                best = (auc, {k: v.clone() for k, v in head.state_dict().items()})
    head.load_state_dict(best[1])
    return head


def fit_velocity_head(g, readout, v_gt, frames, epochs=300, lr=1e-2, wd=1e-2):
    torch.manual_seed(SEED)
    head = ResidualVelocityHead(g.shape[1])
    ho = holdout(frames)
    G, R, V = torch.tensor(g), torch.tensor(readout), torch.tensor(v_gt, dtype=torch.float32)

    def holdout_error():
        with torch.no_grad():
            return float((head(G[ho], R[ho]) - V[ho]).norm(dim=1).mean())

    opt = torch.optim.Adam(head.parameters(), lr=lr, weight_decay=wd)
    best = (holdout_error(), {k: v.clone() for k, v in head.state_dict().items()})
    for epoch in range(epochs):
        opt.zero_grad()
        F.smooth_l1_loss(head(G[~ho], R[~ho]), V[~ho]).backward()
        opt.step()
        if (epoch + 1) % 25 == 0:
            err = holdout_error()
            if err < best[0]:
                best = (err, {k: v.clone() for k, v in head.state_dict().items()})
    head.load_state_dict(best[1])
    return head


def balanced_threshold(y, s):
    """Threshold of highest balanced accuracy on the training split."""
    best = (-1.0, 0.0)
    for t in np.quantile(np.unique(s), np.linspace(0.01, 0.99, 197)):
        pred = s >= t
        b = 0.5 * ((pred & (y == 1)).sum() / max((y == 1).sum(), 1)
                   + (~pred & (y == 0)).sum() / max((y == 0).sum(), 1))
        if b > best[0]:
            best = (b, float(t))
    return best[1]


def velocity_errors(v, v_gt, speed, boxes):
    """Speed, vector, line-of-sight and tangential absolute errors (m/s) per object."""
    u = line_of_sight(boxes)
    t = np.stack([-u[:, 1], u[:, 0]], 1)
    return dict(speed=np.abs(np.linalg.norm(v, axis=1) - speed),
                vector=np.linalg.norm(v - v_gt, axis=1),
                radial=np.abs((v * u).sum(1) - (v_gt * u).sum(1)),
                tangential=np.abs((v * t).sum(1) - (v_gt * t).sum(1)))


def auc(y, s, w=None):
    if w is not None:
        y, s, w = y[w > 0], s[w > 0], w[w > 0]
    return roc_auc_score(y, s, sample_weight=w) if len(np.unique(y)) == 2 else np.nan


def motion_metrics(y, cls, s, threshold=None):
    out = {}
    for c in AUC_CLASSES:
        m = cls == c
        out[c] = dict(roc=auc(y[m], s[m]), pr=average_precision_score(y[m], s[m]))
        if threshold is not None:
            pred, pos = s[m] >= threshold, y[m] == 1
            out[c]['balanced_accuracy'] = 0.5 * ((pred & pos).sum() / pos.sum()
                                                 + (~pred & ~pos).sum() / (~pos).sum())
    out['mean'] = {k: float(np.mean([out[c][k] for c in AUC_CLASSES])) for k in out['Car']}
    return out


def blocks_of(frames, length):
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


def frame_block_length(frame_i, values, frames):
    """Block length from the tau rule on the per-frame mean of ``values``."""
    total, count = np.zeros(len(frames)), np.zeros(len(frames))
    np.add.at(total, frame_i, values)
    np.add.at(count, frame_i, 1)
    has = count > 0
    clips = [frames[i]['clip'] for i in np.where(has)[0]]
    return block_length(total[has] / count[has], clips)


def resampled_weights(frames, frame_i, length):
    """Weights of the samples under block resampling of the frames, N_BOOT times."""
    rng = np.random.default_rng(SEED)
    blk = blocks_of(frames, length)
    for _ in range(N_BOOT):
        pick = rng.integers(0, len(blk), size=len(blk))
        count = np.bincount(np.concatenate([blk[j] for j in pick]), minlength=len(frames))
        yield count[frame_i].astype(float)


def paired_auc_interval(y, cls, frame_i, frames, a, b, length):
    """95% interval of the class-mean AUC of score a minus that of score b."""
    diffs = []
    for w in resampled_weights(frames, frame_i, length):
        diffs.append(np.mean([auc(y[cls == c], a[cls == c], w[cls == c]) for c in AUC_CLASSES])
                     - np.mean([auc(y[cls == c], b[cls == c], w[cls == c])
                                for c in AUC_CLASSES]))
    return np.percentile(diffs, [2.5, 97.5])


def paired_error_interval(err_a, err_b, frame_i, frames, length):
    diffs = []
    for w in resampled_weights(frames, frame_i, length):
        if w.sum() > 0:
            diffs.append(np.average(err_a, weights=w) - np.average(err_b, weights=w))
    return np.percentile(diffs, [2.5, 97.5])


def noise_floor(label_dir):
    """Mean line-of-sight and tangential speed of static reference objects (unridden bicycles and
    racks) over windows of at least 0.9 s (Section III-D)."""
    radial, tangential = [], []
    for path in sorted((Path(label_dir) / 'frames').glob('*.pkl')):
        with open(path, 'rb') as f:
            d = pickle.load(f)
        if d['frame_masked']:
            continue
        for a in d['annotations']:
            if (a['class_name'] not in ('bicycle', 'bicycle_rack') or not a['v_valid']
                    or a['window_s'] < 0.9):
                continue
            c = np.asarray(a['center_radar'], float)[:2]
            if np.linalg.norm(c) < 1e-6:
                continue
            u = c / np.linalg.norm(c)
            v = np.asarray(a['v_radar'], float)[:2]
            radial.append(abs(v @ u))
            tangential.append(abs(v @ np.array([-u[1], u[0]])))
    return float(np.mean(radial)), float(np.mean(tangential)), len(radial)


def ordinal(n):
    return f'{n}' + ('th' if 10 <= n % 100 <= 20 else {1: 'st', 2: 'nd', 3: 'rd'}.get(n % 10, 'th'))


def percentile_sweep(S, radar_dir, pcts=range(40, 101, 2)):
    """Mean speed error of the readout taken at each percentile (training split, Section IV-E)."""
    m = velocity_mask(S)
    errors = defaultdict(list)
    idx = np.where(m)[0]
    by_frame = defaultdict(list)
    for k in idx:
        by_frame[S['frame_i'][k]].append(k)
    for fi, ks in by_frame.items():
        points = load_points(radar_dir, S['frames'][fi]['frame'])
        for k in ks:
            v = member_doppler(points, S['box'][k])
            for p in pcts:
                errors[p].append(abs(abs(at_percentile(v, p)) - S['speed'][k]))
    return {p: float(np.mean(e)) for p, e in errors.items()}


def load_splits(features_dir, labels, radar_dir):
    """Matched samples of the train and val splits saved by dump_stage2_features.py."""

    def split(name):
        pred_dir = osp.join(features_dir, name)
        with open(pred_dir + '.features.pkl', 'rb') as f:
            features = pickle.load(f)
        frames = load_records(pred_dir, labels, f'data/vod/kitti_infos_{name}.pkl')
        return samples(frames, radar_dir, features)

    return split('train'), split('val')


def report(features_dir, baseline_dir, labels='data/vod_motion_labels',
           radar_dir='data/vod/training/velodyne_reduced'):
    """Print Table 5 and the numbers of Section IV-E."""
    T, V = load_splits(features_dir, labels, radar_dir)
    B = samples(load_records(baseline_dir, labels), radar_dir)

    # Fit on the training split.
    mt = np.isin(T['y'], [0, 1])
    anchored = fit_motion_head(T['feats'][mt], T['p90_candidate'][mt], T['y'][mt].astype(float),
                               T['frame'][mt], anchored=True)
    features_only = fit_motion_head(T['feats'][mt], T['p90_candidate'][mt],
                                    T['y'][mt].astype(float), T['frame'][mt], anchored=False)
    mvt = (T['y'] == 1) & T['cap_ok'] & ~np.isnan(T['speed'])
    residual = fit_velocity_head(T['feats'][mvt], T['readout'][mvt],
                                 np.stack(T['v_gt'][mvt]).astype(np.float32), T['frame'][mvt])
    with torch.no_grad():
        train_anchored = anchored(torch.tensor(T['feats'][mt]),
                                  torch.tensor(T['p90_candidate'][mt])).numpy()
    thr_statistic = balanced_threshold(T['y'][mt].astype(int),
                                       T['p90_candidate'][mt].astype(float))
    thr_anchored = balanced_threshold(T['y'][mt].astype(int), train_anchored)
    m5t = velocity_mask(T)
    class_mean = {c: float(T['speed'][m5t & (T['cls'] == c)].mean()) for c in CLASSES}

    # Velocity on the validation split.
    m5 = velocity_mask(V)
    v_gt = np.stack(V['v_gt'])
    with torch.no_grad():
        v_res = residual(torch.tensor(V['feats']), torch.tensor(V['readout'])).numpy()
    e_read = velocity_errors(V['readout'], v_gt, V['speed'], V['box'])
    e_res = velocity_errors(v_res.astype(float), v_gt, V['speed'], V['box'])
    e_class = np.abs(np.array([class_mean[c] for c in V['cls']]) - V['speed'])
    m5b = velocity_mask(B)
    e_base = velocity_errors(B['readout'], np.stack(B['v_gt']), B['speed'], B['box'])

    # Motion state on the validation split.
    mv = np.isin(V['y'], [0, 1])
    y, cls = V['y'][mv].astype(int), V['cls'][mv]
    with torch.no_grad():
        g, pc = torch.tensor(V['feats'][mv]), torch.tensor(V['p90_candidate'][mv])
        s_anchored = anchored(g, pc).numpy().astype(float)
        s_features = features_only(g, pc).numpy().astype(float)
    s_statistic = V['p90'][mv].astype(float)
    mot_stat = motion_metrics(y, cls, s_statistic)
    mot_cand = motion_metrics(y, cls, V['p90_candidate'][mv].astype(float), thr_statistic)
    mot_anch = motion_metrics(y, cls, s_anchored, thr_anchored)
    mot_feat = motion_metrics(y, cls, s_features)
    mb = np.isin(B['y'], [0, 1])
    mot_base = motion_metrics(B['y'][mb].astype(int), B['cls'][mb], B['p90'][mb].astype(float))

    print(f'Table 5 (n = {m5.sum()}; baseline n = {m5b.sum()}): '
          'speed, vector, radial, tangential error (m/s), motion-state AUC')
    rows = [('Class mean speed (train)', dict(speed=e_class), None),
            ('Learned from features', None, mot_feat),
            ('Measurement alone', e_read, mot_stat),
            ('Measurement + residual', e_res, mot_anch),
            ('DopFusion (final)', e_read, mot_anch),
            ('Same readout, baseline', e_base, mot_base)]
    for name, err, mot in rows:
        mask = m5b if name.startswith('Same') else m5
        cells = [f'{err[k][mask].mean():.3f}' if err is not None and k in err else '--'
                 for k in ('speed', 'vector', 'radial', 'tangential')]
        cells.append(f'{mot["mean"]["roc"]:.3f}' if mot is not None else '--')
        print(f'  {name:26s} ' + '  '.join(f'{c:>6s}' for c in cells))

    print('Velocity')
    for c in CLASSES:
        k = m5 & (V['cls'] == c)
        print(f'  {c}: n {k.sum()}, speed {e_read["speed"][k].mean():.3f}, vector '
              f'{e_read["vector"][k].mean():.3f}, radial {e_read["radial"][k].mean():.3f}, '
              f'tangential {e_read["tangential"][k].mean():.3f}')
    floor_r, floor_t, n_ref = noise_floor(labels)
    print(f'  static reference objects (n = {n_ref}): mean line-of-sight speed {floor_r:.3f}, '
          f'tangential {floor_t:.3f}')
    sweep = percentile_sweep(T, radar_dir)
    best = min(sweep, key=sweep.get)
    flat = [p for p in sweep if sweep[p] <= 1.01 * sweep[best]]
    print(f'  training split: lowest speed error at the {ordinal(best)} percentile; within 1% '
          f'of it from the {ordinal(min(flat))} to the {ordinal(max(flat))}')
    tau, length = frame_block_length(V['frame_i'][m5], (e_read['speed'] - e_res['speed'])[m5],
                                     V['frames'])
    lo, hi = paired_error_interval(e_res['vector'][m5], e_read['vector'][m5],
                                   V['frame_i'][m5], V['frames'], length)
    print(f'  vector error with the residual minus that of the readout: '
          f'{e_res["vector"][m5].mean() - e_read["vector"][m5].mean():+.3f} '
          f'(95% interval [{lo:+.3f}, {hi:+.3f}], tau {tau:.1f}, block length {length})')

    print('Motion state (class mean over cars and pedestrians unless named)')
    n_c = {c: ((cls == c) & (y == 1)).sum() for c in AUC_CLASSES}
    n_all = {c: (cls == c).sum() for c in AUC_CLASSES}
    print(f'  labeled detections: cars {n_c["Car"]} moving of {n_all["Car"]}, pedestrians '
          f'{n_c["Pedestrian"]} of {n_all["Pedestrian"]}')
    for name, mot in (('statistic of the refined box', mot_stat),
                      ('statistic of the candidate box', mot_cand), ('anchored head', mot_anch),
                      ('head on the features alone', mot_feat)):
        line = (f'  {name}: AUC {mot["mean"]["roc"]:.4f} (cars {mot["Car"]["roc"]:.4f}, '
                f'pedestrians {mot["Pedestrian"]["roc"]:.4f}), PR-AUC cars {mot["Car"]["pr"]:.3f}, '
                f'pedestrians {mot["Pedestrian"]["pr"]:.3f}')
        if 'balanced_accuracy' in mot['mean']:
            line += f', balanced accuracy at the training threshold ' \
                    f'{mot["mean"]["balanced_accuracy"]:.3f}'
        print(line)
    z = lambda s: (s - s.mean()) / max(s.std(), 1e-9)  # noqa: E731
    tau, length = frame_block_length(V['frame_i'][mv], (2 * y - 1) * (z(s_anchored) - z(s_statistic)),
                                     V['frames'])
    lo, hi = paired_auc_interval(y, cls, V['frame_i'][mv], V['frames'], s_anchored, s_statistic,
                                 length)
    print(f'  anchored head minus statistic: {mot_anch["mean"]["roc"] - mot_stat["mean"]["roc"]:+.4f} '
          f'(95% interval [{lo:+.4f}, {hi:+.4f}], tau {tau:.1f}, block length {length})')
    two = np.isin(cls, AUC_CLASSES)
    prior = {c: float((T['y'][mt & (T['cls'] == c)] == 1).mean()) for c in CLASSES}
    print(f'  class base rates alone, cars and pedestrians pooled: AUC '
          f'{auc(y[two], np.array([prior[c] for c in cls[two]])):.3f}')
    clean_m, clean_v = mv & V['clean'], m5 & V['clean']
    clean_mot = motion_metrics(V['y'][clean_m].astype(int), V['cls'][clean_m],
                               V['p90'][clean_m].astype(float))
    print(f'  clean subset: AUC {clean_mot["mean"]["roc"]:.3f}, speed error '
          f'{e_read["speed"][clean_v].mean():.3f} (n = {clean_v.sum()})')


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('features', help='output folder of dump_stage2_features.py with '
                        'its train and val splits')
    parser.add_argument('baseline', help='predictions of the baseline on the val split')
    parser.add_argument('--labels', default='data/vod_motion_labels')
    parser.add_argument('--radar-dir', default='data/vod/training/velodyne_reduced')
    args = parser.parse_args()
    from mmdet3d.utils import register_all_modules
    register_all_modules(init_default_scope=True)
    report(args.features, args.baseline, args.labels, args.radar_dir)


if __name__ == '__main__':
    main()
