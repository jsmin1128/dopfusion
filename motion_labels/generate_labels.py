"""Derive per-object velocity and motion-state labels for VoD from the annotated tracks (Section III-D)."""
import argparse
import csv
import json
import os
import os.path as osp
import pickle
from collections import defaultdict

import numpy as np

# Clip table of the VoD devkit (docs/SENSORS_AND_DATA.md): name, first frame, last frame, split.
CLIPS = [('delft_1', 0, 543, 'val'), ('delft_2', 544, 1311, 'train'), ('delft_3', 1312, 1802, 'train'),
         ('delft_4', 1803, 2199, 'train'), ('delft_6', 2200, 2531, 'train'), ('delft_7', 2532, 2797, 'test'),
         ('delft_8', 2798, 3276, 'test'), ('delft_9', 3277, 3574, 'train'), ('delft_10', 3575, 3609, 'val'),
         ('delft_11', 3610, 4047, 'train'), ('delft_12', 4049, 4386, 'train'), ('delft_13', 4387, 4651, 'train'),
         ('delft_14', 4652, 5085, 'val'), ('delft_16', 6334, 6570, 'test'), ('delft_18', 6571, 6758, 'test'),
         ('delft_19', 6759, 7542, 'train'), ('delft_20', 7543, 7899, 'test'), ('delft_21', 7900, 8197, 'test'),
         ('delft_22', 8198, 8480, 'val'), ('delft_23', 8481, 8748, 'train'), ('delft_24', 8749, 9095, 'train'),
         ('delft_25', 9096, 9517, 'test'), ('delft_26', 9518, 9775, 'train'), ('delft_27', 9776, 9930, 'train')]
# Each track (clip, track id) is followed in the odometry frame. The window of frame f is the run
# of consecutive observations of the track within f +/- HALF_WINDOW frames; it ends at a frame
# without an annotation, at a masked frame and at a gap above MAX_OBS_GAP. With at least MIN_OBS
# observations, the planar velocity is the component-wise median of the displacement rates of
# all observation pairs at least MIN_PAIR_FRAMES apart (Theil-Sen). Labels: moving at
# >= THETA_MOVING, static at <= THETA_STATIC, -1 in between or without a velocity. The first
# MASK_FIRST frames of each clip and frames without a pose are masked.
HALF_WINDOW = 5       # frames
MIN_PAIR_FRAMES = 5   # frames between the two observations of a pair
MIN_OBS = 7           # observations needed for a velocity
MAX_OBS_GAP = 0.15    # s, a larger gap between observations ends the window
MASK_FIRST = 10       # masked frames at the start of each clip
NOMINAL_DT = 0.1001   # s, frame interval where no timestamp is available
MASKED_SPEED = -1.0
THETA_MOVING = 0.5    # m/s
THETA_STATIC = 0.2    # m/s


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--vod-root', required=True,
                        help='view_of_delft_PUBLIC folder (pose, calibration, ImageSets)')
    parser.add_argument('--track-labels', required=True,
                        help='label_2 folder of label_2_with_track_ids.zip (VoD labels with track ids)')
    parser.add_argument('--timestamps', default='data/vod_motion_labels/frame_timestamps.json',
                        help='output of build_frame_timestamps.py')
    parser.add_argument('--out', default='data/vod_motion_labels')
    return parser.parse_args()


def clip_of(frame):
    for name, a, b, split in CLIPS:
        if a <= frame <= b:
            return name, a, split
    raise KeyError(frame)


def read_labels(path):
    rows = []
    with open(path) as f:
        lines = f.read().splitlines()
    for line in lines:
        t = line.split()
        if len(t) < 15:
            continue
        # The track id is stored in the truncation column.
        rows.append(dict(class_name=t[0], track_id=int(float(t[1])), occluded=int(float(t[2])), alpha=float(t[3]),
                         bbox_2d=[float(x) for x in t[4:8]], dims_hwl=[float(x) for x in t[8:11]],
                         loc_cam=[float(x) for x in t[11:14]], rot_y=float(t[14])))
    return rows


def read_calib_tr(path):
    with open(path) as f:
        for line in f.read().splitlines():
            if line.startswith('Tr_velo_to_cam'):
                T = np.eye(4)
                T[:3, :] = np.array(line.split(':', 1)[1].split(), float).reshape(3, 4)
                return T
    raise ValueError(path)


def read_pose_cam_to_odom(pose_dir, frame):
    path = osp.join(pose_dir, f'{frame:05d}.json')
    if not osp.exists(path):
        return None
    with open(path) as f:
        for line in f.read().splitlines():
            line = line.strip()
            if line:
                rec = json.loads(line)
                if 'odomToCamera' in rec:
                    # Despite the name, this maps camera to odometry: p_odom = T @ p_cam.
                    return np.array(rec['odomToCamera'], float).reshape(4, 4)
    return None


def hom(T, p):
    return (T @ np.append(np.asarray(p, float), 1.0))[:3]


def window_velocity(obs):
    """obs: [(t, xy)] consecutive frames. Returns (v_xy or None, reason, span, n_obs, n_pairs)."""
    n = len(obs)
    span = float(obs[-1][0] - obs[0][0]) if n else 0.0
    if n < 2:
        return None, 'single_obs', span, n, 0
    if n < MIN_OBS:
        return None, 'short_window', span, n, 0
    pairs = [(a, b) for a in range(n) for b in range(a + MIN_PAIR_FRAMES, n)]
    V = np.array([(obs[b][1] - obs[a][1]) / (obs[b][0] - obs[a][0]) for a, b in pairs])
    return np.median(V, axis=0), 'ok', span, n, len(pairs)


def contiguous_run(obs_all, f):
    """Run [lo, hi] around f within the half window. cut: the window held observations outside the run."""
    lo = hi = f
    while (lo - 1 in obs_all and f - (lo - 1) <= HALF_WINDOW
           and obs_all[lo][0] - obs_all[lo - 1][0] <= MAX_OBS_GAP + 1e-6):
        lo -= 1
    while (hi + 1 in obs_all and (hi + 1) - f <= HALF_WINDOW
           and obs_all[hi + 1][0] - obs_all[hi][0] <= MAX_OBS_GAP + 1e-6):
        hi += 1
    cut = any(g in obs_all for g in range(f - HALF_WINDOW, f + HALF_WINDOW + 1) if g < lo or g > hi)
    return lo, hi, cut


def main():
    args = parse_args()
    pose_dir = osp.join(args.vod_root, 'lidar', 'training', 'pose')
    calib_lidar = osp.join(args.vod_root, 'lidar', 'training', 'calib')
    calib_radar = osp.join(args.vod_root, 'radar_5frames', 'training', 'calib')
    imagesets = osp.join(args.vod_root, 'radar_5frames', 'ImageSets')
    with open(args.timestamps) as f:
        ts_table = json.load(f)['frames']
    frames = []
    for split_file in ('train.txt', 'val.txt'):
        with open(osp.join(imagesets, split_file)) as f:
            frames += [int(x) for x in f.read().split()]
    frames = sorted(frames)

    meta = {}
    for f in frames:
        name, first, split = clip_of(f)
        T = read_pose_cam_to_odom(pose_dir, f)
        idx = f - first
        reason = 'clip_start' if idx < MASK_FIRST else ('no_pose' if T is None else '')
        t_us = ts_table.get(f'{f:05d}', {}).get('timestamp_us')
        meta[f] = dict(clip=name, split=split, index_in_clip=idx, T=T, masked=bool(reason), mask_reason=reason,
                       timestamp_us=t_us, dt_source='timestamp' if t_us is not None else 'nominal')
    t_of = {}
    for name, a, b, split in CLIPS:
        for f in range(a, b + 1):
            if f in meta:
                t_us = meta[f]['timestamp_us']
                t_of[f] = t_us / 1e6 if t_us is not None else (f - a) * NOMINAL_DT
    tr_lidar = {f: read_calib_tr(osp.join(calib_lidar, f'{f:05d}.txt')) for f in frames}
    tr_radar = {f: read_calib_tr(osp.join(calib_radar, f'{f:05d}.txt')) for f in frames}

    # Box centers (KITTI location is the bottom center in the camera frame) and tracks.
    per_frame = {}
    tracks = defaultdict(list)
    for f in frames:
        m = meta[f]
        annos = []
        for r in read_labels(osp.join(args.track_labels, f'{f:05d}.txt')):
            h = r['dims_hwl'][0]
            c_cam = np.array([r['loc_cam'][0], r['loc_cam'][1] - h / 2.0, r['loc_cam'][2]])
            c_odom = hom(m['T'], c_cam) if m['T'] is not None else None
            a = dict(r, center_cam=c_cam.tolist(), center_odom=(c_odom.tolist() if c_odom is not None else None),
                     center_lidar=hom(np.linalg.inv(tr_lidar[f]), c_cam).tolist(),
                     center_radar=hom(np.linalg.inv(tr_radar[f]), c_cam).tolist())
            annos.append(a)
            if r['class_name'] != 'DontCare' and c_odom is not None and not m['masked']:
                tracks[(m['clip'], r['track_id'])].append((f, t_of[f], c_odom[:2]))
        per_frame[f] = annos
    for k in tracks:
        tracks[k].sort()
    track_obs = {k: {fr: (t, xy) for fr, t, xy in v} for k, v in tracks.items()}

    rows = []
    for f in frames:
        m = meta[f]
        R_r = np.linalg.inv(tr_radar[f])[:3, :3]
        R_l = np.linalg.inv(tr_lidar[f])[:3, :3]
        R_oc = m['T'][:3, :3] if m['T'] is not None else None
        for a in per_frame[f]:
            a.update(v_odom=None, speed=MASKED_SPEED, v_radar=None, v_lidar=None, window_s=0.0, n_obs=0, n_pairs=0,
                     v_valid=False, v_reason='', dt_source=m['dt_source'], y_motion=-1,
                     win_first=None, win_last=None, window_cut=False)
            if a['class_name'] == 'DontCare':
                a['v_reason'] = 'dontcare'
                continue
            if m['masked']:
                a['v_reason'] = 'frame_masked:' + m['mask_reason']
                continue
            obs_all = track_obs.get((m['clip'], a['track_id']), {})
            lo, hi, cut = contiguous_run(obs_all, f)
            obs = [obs_all[g] for g in range(lo, hi + 1)]
            v, reason, span, n_obs, n_pairs = window_velocity(obs)
            a.update(window_s=round(span, 4), n_obs=n_obs, n_pairs=n_pairs, v_reason=reason,
                     win_first=lo, win_last=hi, window_cut=bool(cut))
            if v is None:
                continue
            v_cam = R_oc.T @ np.array([v[0], v[1], 0.0])  # odometry to camera, rotation only
            spd = float(np.hypot(v[0], v[1]))
            a.update(v_odom=[float(v[0]), float(v[1])], speed=spd,
                     v_radar=(R_r @ v_cam)[:2].tolist(), v_lidar=(R_l @ v_cam)[:2].tolist(), v_valid=True,
                     y_motion=(1 if spd >= THETA_MOVING else 0 if spd <= THETA_STATIC else -1))
        for a in per_frame[f]:
            cr = a['center_radar']
            rows.append([f'{f:05d}', m['clip'], m['split'], m['index_in_clip'], a['track_id'], a['class_name'],
                         a['occluded'], round(float(np.hypot(cr[0], cr[1])), 3),
                         round(a['speed'], 4) if a['v_valid'] else MASKED_SPEED,
                         *(np.round(a['v_odom'], 4).tolist() if a['v_odom'] else ['', '']),
                         a['window_s'], a['n_obs'], a['n_pairs'], int(a['v_valid']), a['v_reason'], a['y_motion'],
                         int(a['window_cut']), a['win_first'] if a['win_first'] is not None else '',
                         a['win_last'] if a['win_last'] is not None else '',
                         int(m['masked']), m['mask_reason'], m['dt_source']])

    out = args.out
    os.makedirs(osp.join(out, 'frames'), exist_ok=True)
    for f in frames:
        m = meta[f]
        with open(osp.join(out, 'frames', f'{f:05d}.pkl'), 'wb') as fh:
            pickle.dump(dict(frame=f'{f:05d}', clip=m['clip'], split=m['split'], index_in_clip=m['index_in_clip'],
                             timestamp_us=m['timestamp_us'], dt_source=m['dt_source'], frame_masked=m['masked'],
                             mask_reason=m['mask_reason'], annotations=per_frame[f]), fh, protocol=4)
    with open(osp.join(out, 'objects.csv'), 'w', newline='') as fh:
        w = csv.writer(fh)
        w.writerow(['frame', 'clip', 'split', 'index_in_clip', 'track_id', 'class', 'occluded', 'range_radar',
                    'speed', 'vx_odom', 'vy_odom', 'window_s', 'n_obs', 'n_pairs', 'v_valid', 'v_reason', 'y_motion',
                    'window_cut', 'win_first', 'win_last', 'frame_masked', 'mask_reason', 'dt_source'])
        w.writerows(rows)
    with open(osp.join(out, 'frame_index.csv'), 'w', newline='') as fh:
        w = csv.writer(fh)
        w.writerow(['frame', 'clip', 'split', 'index_in_clip', 'timestamp_us', 'dt_source', 'has_pose', 'masked',
                    'mask_reason'])
        for f in frames:
            m = meta[f]
            w.writerow([f'{f:05d}', m['clip'], m['split'], m['index_in_clip'], m['timestamp_us'], m['dt_source'],
                        int(m['T'] is not None), int(m['masked']), m['mask_reason']])
    with open(osp.join(out, 'tracks.csv'), 'w', newline='') as fh:
        w = csv.writer(fh)
        w.writerow(['clip', 'track_id', 'class', 'split', 'first', 'last', 'n_frames', 'n_valid', 'speed_median',
                    'speed_p90'])
        by_trk = defaultdict(list)
        for f in frames:
            for a in per_frame[f]:
                if a['class_name'] != 'DontCare':
                    by_trk[(meta[f]['clip'], a['track_id'], a['class_name'])].append((f, a))
        for (clip, tid, cls), lst in sorted(by_trk.items()):
            sp = [a['speed'] for _, a in lst if a['v_valid']]
            w.writerow([clip, tid, cls, meta[lst[0][0]]['split'], lst[0][0], lst[-1][0], len(lst), len(sp),
                        round(float(np.median(sp)), 4) if sp else '',
                        round(float(np.percentile(sp, 90)), 4) if sp else ''])

    masked = defaultdict(int)
    for f in frames:
        if meta[f]['masked']:
            masked[(meta[f]['clip'], meta[f]['mask_reason'])] += 1
    lab = defaultdict(int)
    for v in per_frame.values():
        for a in v:
            if a['class_name'] != 'DontCare':
                lab[f"{a['class_name']}:{a['y_motion']}"] += 1
    summary = dict(n_frames=len(frames),
                   n_annotations=sum(len(v) for v in per_frame.values()),
                   n_velocity_valid=sum(a['v_valid'] for v in per_frame.values() for a in v),
                   n_ts_frames=sum(1 for f in frames if meta[f]['timestamp_us'] is not None),
                   masked_frames={f'{k[0]}:{k[1]}': v for k, v in sorted(masked.items())},
                   n_window_cut=sum(a['window_cut'] for v in per_frame.values() for a in v),
                   labels={k: lab[k] for k in sorted(lab)},
                   params=dict(half_window_frames=HALF_WINDOW, min_pair_frames=MIN_PAIR_FRAMES, min_obs=MIN_OBS,
                               max_obs_gap_s=MAX_OBS_GAP, mask_first_frames=MASK_FIRST, nominal_dt_s=NOMINAL_DT,
                               theta_moving=THETA_MOVING, theta_static=THETA_STATIC))
    with open(osp.join(out, '_summary.json'), 'w') as fh:
        json.dump(summary, fh, indent=1)
    print(json.dumps(summary, indent=1))


if __name__ == '__main__':
    main()
