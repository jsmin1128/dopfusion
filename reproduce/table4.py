"""Table 4 and Section IV-D: Moving AP on the VoD validation set, with its checks."""
import argparse
import math
import os.path as osp
import statistics
import sys

sys.path.insert(0, osp.join(osp.dirname(osp.dirname(osp.abspath(__file__))), 'evaluation'))
from match_detections import load_records  # noqa: E402
from moving_ap import (CLASSES, block_length, blocks, evaluate, interval,  # noqa: E402
                       paired_block_bootstrap, tp_minus_fp)
from official_ap import best_by_ap40_sum, run_ap  # noqa: E402

DOPFUSION = ('dopfusion_vod_run1', 'dopfusion_vod_run2', 'dopfusion_vod_run3')
BASELINE = ('mssf_pp_vod_run1', 'mssf_pp_vod_run2', 'mssf_pp_vod_run3')
BAND = list(range(32, 41))
KEYS = CLASSES + ('mAP', )
THRESHOLDS = (0.3, 0.4, 0.5, 0.6, 0.7)  # m/s, moving-label sweep
BLOCK_LENGTHS = (5, 10, 20, 40)  # frames


def pred_dir(work_dirs, run, epoch):
    return osp.join(work_dirs, run, 'predictions', f'epoch_{epoch}')


def band_results(records, target=1, theta=None):
    """{run: [EAA result per epoch]}."""
    return {run: [evaluate(frames, target, theta=theta)['EAA'] for frames in per_epoch]
            for run, per_epoch in records.items()}


def pooled(results, ap, key):
    return [r[ap][key] for per_run in results.values() for r in per_run]


def cell(r, key):
    return f'{r["AP11"][key]:.2f} ({r["AP40"][key]:.2f})'


def band_cell(results, key):
    m11, s11 = statistics.mean(pooled(results, 'AP11', key)), statistics.pstdev(
        pooled(results, 'AP11', key))
    m40, s40 = statistics.mean(pooled(results, 'AP40', key)), statistics.pstdev(
        pooled(results, 'AP40', key))
    return f'{m11:.2f}±{s11:.2f} ({m40:.2f}±{s40:.2f})'


def band_margin(ours, base, ap, key):
    return statistics.mean(pooled(ours, ap, key)) - statistics.mean(pooled(base, ap, key))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--work-dirs', default='work_dirs')
    parser.add_argument('--labels', default='data/vod_motion_labels')
    parser.add_argument('--n-boot', type=int, default=2000)
    args = parser.parse_args()
    from mmdet3d.utils import register_all_modules
    register_all_modules(init_default_scope=True)

    records = {run: [load_records(pred_dir(args.work_dirs, run, e), args.labels) for e in BAND]
               for run in DOPFUSION + BASELINE}
    ours_rec = {r: records[r] for r in DOPFUSION}
    base_rec = {r: records[r] for r in BASELINE}
    final = BAND[-1]
    reported = best_by_ap40_sum(
        run_ap('vod', osp.join(args.work_dirs, DOPFUSION[0], 'predictions'), BAND))
    base_selected = best_by_ap40_sum(
        run_ap('vod', osp.join(args.work_dirs, BASELINE[0], 'predictions'), BAND))

    ours = band_results(ours_rec)
    base = band_results(base_rec)
    print('Moving AP, entire annotated area: AP11 (AP40)')
    print(f'{"":36s}' + ''.join(f'{k:>24s}' for k in KEYS))
    print(f'{"MSSF-PP reproduction, epoch " + str(final):36s}'
          + ''.join(f'{cell(base[BASELINE[0]][-1], k):>24s}' for k in KEYS))
    print(f'{"DopFusion, epoch " + str(reported):36s}' + ''.join(
        f'{cell(ours[DOPFUSION[0]][BAND.index(reported)], k):>24s}' for k in KEYS))
    print(f'{"MSSF-PP reproduction, band mean":36s}'
          + ''.join(f'{band_cell(base, k):>24s}' for k in KEYS))
    print(f'{"DopFusion, band mean":36s}' + ''.join(f'{band_cell(ours, k):>24s}' for k in KEYS))
    frames = records[DOPFUSION[0]][-1]
    res = evaluate(frames)['EAA']
    print('Moving ground truth: ' + ', '.join(
        f'{c} {res["n_gt"][c]} boxes in {res["n_tracks"][c]} tracks' for c in CLASSES))
    for ap in ('AP11', 'AP40'):
        print(f'Band-mean margin {ap}: ' + '  '.join(
            f'{k} {band_margin(ours, base, ap, k):+.2f}' for k in KEYS))

    # Static objects as positives (Section IV-D).
    ours_s, base_s = band_results(ours_rec, 0), band_results(base_rec, 0)
    all_gt = evaluate(frames, None)['EAA']['n_gt']
    static_gt = evaluate(frames, 0)['EAA']['n_gt']
    print('\nStatic objects as positives (band means)')
    print('  static share of the annotations: ' + ', '.join(
        f'{c} {static_gt[c]} of {all_gt[c]} ({100 * static_gt[c] / all_gt[c]:.0f}%)'
        for c in CLASSES))
    for ap in ('AP11', 'AP40'):
        per = {c: band_margin(ours_s, base_s, ap, c) for c in CLASSES}
        moving = {c: band_margin(ours, base, ap, c) for c in CLASSES}
        print(f'  {ap}: ' + '  '.join(f'{c} {per[c]:+.2f}' for c in CLASSES)
              + f'  | cars and pedestrians: static {(per["Car"] + per["Pedestrian"]) / 2:+.2f}, '
              f'moving {(moving["Car"] + moving["Pedestrian"]) / 2:+.2f}')

    # Moving-label threshold sweep.
    print('\nMoving-label threshold sweep (band-mean margin, mAP)')
    sweep = {}
    for theta in THRESHOLDS:
        o, b = band_results(ours_rec, theta=theta), band_results(base_rec, theta=theta)
        sweep[theta] = {ap: band_margin(o, b, ap, 'mAP') for ap in ('AP11', 'AP40')}
        print(f'  {theta:.1f} m/s: AP11 {sweep[theta]["AP11"]:+.2f}  AP40 {sweep[theta]["AP40"]:+.2f}')
    for ap in ('AP11', 'AP40'):
        values = [s[ap] for s in sweep.values()]
        print(f'  {ap}: {min(values):+.2f} to {max(values):+.2f}')

    # Our weakest checkpoint against the baseline's strongest.
    print('\nAdversarial pairing (min over ours minus max over the baseline, 27 each): ' + '  '.join(
        f'{ap} {min(pooled(ours, ap, "mAP")) - max(pooled(base, ap, "mAP")):+.2f}'
        for ap in ('AP11', 'AP40')))

    # Paired block bootstrap of the reported pair.
    a = records[DOPFUSION[0]][BAND.index(reported)]
    print(f'\nPaired block bootstrap, DopFusion epoch {reported}, {args.n_boot} resamples')
    for base_epoch in (final, base_selected):
        b = records[BASELINE[0]][BAND.index(base_epoch)]
        tau, main_length = block_length(tp_minus_fp(a) - tp_minus_fp(b), [f['clip'] for f in a])
        obs_a, obs_b = evaluate(a)['EAA'], evaluate(b)['EAA']
        print(f'  baseline epoch {base_epoch}: autocorrelation time {tau:.1f} frames, '
              f'main block length {main_length}')
        for length in BLOCK_LENGTHS:
            diffs = paired_block_bootstrap(a, b, length, n_boot=args.n_boot)
            for ap in ('AP11', 'AP40'):
                cells = []
                for k in KEYS:
                    lo, hi = interval(diffs[ap][k])
                    cells.append(f'{k} {obs_a[ap][k] - obs_b[ap][k]:+.2f} [{lo:+.2f}, {hi:+.2f}]')
                print(f'    {length:2d} frames ({len(blocks(a, length))} blocks) {ap}: '
                      + '  '.join(cells))

    # Seed pairings: band mean of each run.
    print('\nSeed pairings (band mean per run, DopFusion minus baseline)')
    for ap in ('AP11', 'AP40'):
        for k in KEYS:
            diffs = [statistics.mean(r[ap][k] for r in ours[o])
                     - statistics.mean(r[ap][k] for r in base[b])
                     for o in DOPFUSION for b in BASELINE]
            print(f'  {ap} {k}: DopFusion ahead in {sum(d > 0 for d in diffs)} of {len(diffs)}, '
                  f'smallest margin {min(diffs):+.2f}')
    n = len(DOPFUSION)
    print(f'  all nine ahead: one-sided exact Mann-Whitney p = 1/{math.comb(2 * n, n)} '
          f'= {1 / math.comb(2 * n, n):.2f}')


if __name__ == '__main__':
    main()
