"""Assign a timestamp to every VoD frame from the VoD prediction set (nuScenes format)."""
import argparse
import json
import os
import os.path as osp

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
# The detection release has no timestamps, and the `frame` field of the prediction set is not the
# KITTI frame id. Both come from the same odometry, so frames are matched by trajectory: the
# UTMToCamera translation of a pose file is the camera position in UTM, and ego_pose.translation
# is the vehicle origin in UTM, a constant offset away in the vehicle frame. Per clip, frames are
# assigned to samples monotonically by dynamic programming (minimum total distance), the offset
# is re-estimated, and this repeats. Clips without a scene in the prediction set keep nominal timing.
O_INIT = np.array([1.786, 0.216])  # camera minus vehicle origin, vehicle frame xy (m), from the calibration
WINDOW = 12                        # max |sample index - frame index| within a clip
NOMINAL_DT_US = 100_100            # median sample interval of the prediction set


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--vod-root', required=True,
                        help='view_of_delft_PUBLIC folder (reads lidar/training/pose)')
    parser.add_argument('--prediction-root', required=True,
                        help='vod_official/v1.0-trainval folder of the VoD prediction release')
    parser.add_argument('--out', default='data/vod_motion_labels/frame_timestamps.json')
    return parser.parse_args()


def read_pose_utm(pose_dir, frame):
    path = osp.join(pose_dir, f'{frame:05d}.json')
    if not osp.exists(path):
        return None
    with open(path) as f:
        for line in f.read().splitlines():
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            if 'UTMToCamera' in rec:
                return np.array(rec['UTMToCamera'], float).reshape(4, 4)[:3, 3]
    return None


def quat_yaw(q):
    w, x, y, z = q
    return np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))


def rot(yaw):
    c, s = np.cos(yaw), np.sin(yaw)
    return np.array([[c, -s], [s, c]])


def dp_assign(c, chat, window=WINDOW):
    """Strictly increasing assignment of frames i to samples j that minimizes the summed distance."""
    n, m = len(c), len(chat)
    INF = 1e18
    dp = np.full((n, m), INF)
    arg = np.full((n, m), -1, int)
    for i in range(n):
        lo, hi = max(0, i - window), min(m, i + window + 1)
        d = np.linalg.norm(chat[lo:hi] - c[i], axis=1)
        if i == 0:
            dp[0, lo:hi] = d
            continue
        prev = dp[i - 1]
        pm = np.full(m, INF)
        pa = np.full(m, -1, int)
        best, bj = INF, -1
        for j in range(m):
            pm[j], pa[j] = best, bj
            if prev[j] < best:
                best, bj = prev[j], j
        for k, j in enumerate(range(lo, hi)):
            if pm[j] < INF:
                dp[i, j] = pm[j] + d[k]
                arg[i, j] = pa[j]
    j = int(np.argmin(dp[n - 1]))
    path = [j]
    for i in range(n - 1, 0, -1):
        j = arg[i, j]
        path.append(j)
    return path[::-1]


def main():
    args = parse_args()
    pose_dir = osp.join(args.vod_root, 'lidar', 'training', 'pose')

    def load(name):
        with open(osp.join(args.prediction_root, f'{name}.json')) as f:
            return json.load(f)

    samples, scenes, egos = load('sample'), load('scene'), load('ego_pose')
    ego_by_ts = {e['timestamp']: e for e in egos}
    scene_by_name = {s['name']: s['token'] for s in scenes}
    out, summary = {}, {}
    o = O_INIT.copy()
    for name, first, last, split in CLIPS:
        tok = scene_by_name.get('scene-' + name.split('_')[1])
        frames = list(range(first, last + 1))
        if tok is None:
            for f in frames:
                out[f] = dict(json_frame=None, token=None, timestamp_us=None, residual_m=None, method='nominal')
            summary[name] = dict(split=split, scene=None, n_frames=len(frames), method='nominal')
            continue
        ss = sorted([s for s in samples if s['scene_token'] == tok], key=lambda s: s['timestamp'])
        t = np.array([ego_by_ts[s['timestamp']]['translation'][:2] for s in ss])
        yaw = np.array([quat_yaw(ego_by_ts[s['timestamp']]['rotation']) for s in ss])
        cam = {f: read_pose_utm(pose_dir, f) for f in frames}
        fr_ok = [f for f in frames if cam[f] is not None]
        for _ in range(3):
            chat = t + np.einsum('nij,j->ni', np.stack([rot(y) for y in yaw]), o)
            c_full = np.zeros((len(frames), 2))
            mask = np.zeros(len(frames), bool)
            for f in fr_ok:
                c_full[f - first] = cam[f][:2]
                mask[f - first] = True
            # A frame without a pose takes a neighbor's position so the assignment stays connected.
            for k in range(len(frames)):
                if not mask[k]:
                    nb = [kk for kk in (k - 1, k + 1, k - 2, k + 2) if 0 <= kk < len(frames) and mask[kk]]
                    c_full[k] = c_full[nb[0]] if nb else c_full[mask][0]
            path = dp_assign(c_full, chat)
            res = np.array([np.linalg.norm(c_full[k] - chat[path[k]]) for k in range(len(frames)) if mask[k]])
            diffs = np.array([rot(yaw[path[k]]).T @ (c_full[k] - t[path[k]])
                              for k in range(len(frames)) if mask[k]])
            o_new = np.median(diffs, axis=0)
            if np.linalg.norm(o_new - o) < 1e-3:
                break
            o = o_new
        drift = [path[k] - k for k in range(len(frames))]
        for k, f in enumerate(frames):
            s = ss[path[k]]
            out[f] = dict(json_frame=s['frame'], token=s['token'], timestamp_us=s['timestamp'],
                          residual_m=(float(np.linalg.norm(c_full[k] - chat[path[k]])) if mask[k] else None),
                          method='utm-dp' if mask[k] else 'interp')
        used = set(path)
        summary[name] = dict(split=split, scene='scene-' + name.split('_')[1], n_frames=len(frames),
                             n_samples=len(ss), n_no_pose=int((~mask).sum()), res_median=float(np.median(res)),
                             res_p95=float(np.percentile(res, 95)), res_max=float(res.max()),
                             drift_min=int(min(drift)), drift_max=int(max(drift)),
                             unused_samples=int(len(ss) - len(used)), method='utm-dp')
        ts = np.array([out[f]['timestamp_us'] for f in frames]) / 1e6
        d = np.diff(ts)
        summary[name].update(dt_median=float(np.median(d)), dt_max=float(d.max()),
                             n_dt_gt_0_15=int((d > 0.15).sum()), n_dt_le_0=int((d <= 0).sum()))
        print(f'{name:9s} {split:5s} frames {len(frames):4d} samples {len(ss):4d} | '
              f'residual median {np.median(res):.3f} m, max {res.max():.3f} m | '
              f'frame interval median {np.median(d):.4f} s, max {d.max():.4f} s')
    print(f'camera offset from the vehicle origin: {o.round(3).tolist()} m')
    summary['_offset_cam_minus_ego_xy'] = o.round(4).tolist()
    summary['_nominal_dt_us'] = NOMINAL_DT_US
    if osp.dirname(args.out):
        os.makedirs(osp.dirname(args.out), exist_ok=True)
    with open(args.out, 'w') as f:
        json.dump({'frames': {f'{k:05d}': v for k, v in out.items()}, '_summary': summary}, f, indent=0)
    print(f'{len(out)} frames written to {args.out}')


if __name__ == '__main__':
    main()
