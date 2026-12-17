"""Table 6 and Section IV-F: ablation study on the VoD validation set."""
import argparse
import os.path as osp
import statistics
import sys

sys.path.insert(0, osp.join(osp.dirname(osp.dirname(osp.abspath(__file__))), 'evaluation'))
from match_detections import load_records  # noqa: E402
from moving_ap import CLASSES, evaluate  # noqa: E402
from official_ap import run_ap  # noqa: E402

DOPFUSION = ('dopfusion_vod_run1', 'dopfusion_vod_run2', 'dopfusion_vod_run3')
BASELINE = ('mssf_pp_vod_run1', 'mssf_pp_vod_run2', 'mssf_pp_vod_run3')
VARIANTS = {'w/o motion comp.': 'ablation/without_motion_compensation',
            'w/o grid attention': 'ablation/without_grid_attention',
            'w/o physical prior': 'ablation/without_physical_prior',
            'w/o Doppler (Stage 2)': 'ablation/without_stage2_doppler',
            'w/o motion scorer': 'ablation/without_motion_scorer'}
UNIFORM = 'ablation/uniform_assignment'
BAND = list(range(32, 41))
COLUMNS = ('EAA AP11', 'DCA AP11', 'EAA AP40', 'DCA AP40', 'Moving AP11', 'Moving AP40')


def run_values(work_dirs, run, labels):
    """Per band checkpoint: the six table columns and the per-class entries behind them."""
    official = run_ap('vod', osp.join(work_dirs, run, 'predictions'), BAND)
    out = []
    for e in BAND:
        r = official[e]
        moving = evaluate(load_records(osp.join(work_dirs, run, 'predictions', f'epoch_{e}'),
                                       labels))['EAA']
        v = {'EAA AP11': r['EAA']['AP11']['mAP'], 'DCA AP11': r['DCA']['AP11']['mAP'],
             'EAA AP40': r['EAA']['AP40']['mAP'], 'DCA AP40': r['DCA']['AP40']['mAP'],
             'Moving AP11': moving['AP11']['mAP'], 'Moving AP40': moving['AP40']['mAP']}
        for c in CLASSES:
            v[f'EAA AP40 {c}'] = r['EAA']['AP40'][c]
            v[f'DCA AP11 {c}'] = r['DCA']['AP11'][c]
            v[f'DCA AP40 {c}'] = r['DCA']['AP40'][c]
            v[f'Moving AP40 {c}'] = moving['AP40'][c]
        out.append(v)
    return out


def band_mean(values):
    return {k: statistics.mean(v[k] for v in values) for k in values[0]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--work-dirs', default='work_dirs')
    parser.add_argument('--labels', default='data/vod_motion_labels')
    args = parser.parse_args()
    from mmdet3d.utils import register_all_modules
    register_all_modules(init_default_scope=True)

    seeds = [band_mean(run_values(args.work_dirs, run, args.labels)) for run in DOPFUSION]
    full = {k: statistics.mean(s[k] for s in seeds) for k in seeds[0]}
    spread = {k: max(s[k] for s in seeds) - min(s[k] for s in seeds) for k in seeds[0]}
    base = band_mean([v for run in BASELINE for v in run_values(args.work_dirs, run, args.labels)])
    variants = {name: band_mean(run_values(args.work_dirs, run, args.labels))
                for name, run in VARIANTS.items()}

    print('Ablation on the VoD validation set: full = mean over three runs, variants = change '
          'of the band mean, * = change larger than the seed spread')
    print(f'{"":24s}' + ''.join(f'{c:>13s}' for c in COLUMNS))
    print(f'{"DopFusion (full)":24s}' + ''.join(f'{full[c]:13.2f}' for c in COLUMNS))
    print(f'{"Seed spread":24s}' + ''.join(f'{spread[c]:13.2f}' for c in COLUMNS))
    for name, v in variants.items():
        cells = [f'{v[c] - full[c]:+.2f}' + ('*' if abs(v[c] - full[c]) > spread[c] else ' ')
                 for c in COLUMNS]
        print(f'{name:24s}' + ''.join(f'{x:>13s}' for x in cells))
    print(f'{"MSSF-PP reproduction":24s}' + ''.join(f'{base[c]:13.2f}' for c in COLUMNS)
          + '   (mean of its 27 band checkpoints)')

    official = COLUMNS[:4]
    within = sum(abs(v[c] - full[c]) <= spread[c] for v in variants.values() for c in official)
    print(f'\nOfficial entries within the seed spread: {within} of {len(variants) * len(official)}')
    print('Moving AP40 change per class:')
    for name, v in variants.items():
        print(f'  {name:24s}' + '  '.join(
            f'{c} {v[f"Moving AP40 {c}"] - full[f"Moving AP40 {c}"]:+.2f}' for c in CLASSES))
    print('Corridor AP11 change per class, and the share of the mAP change from cyclists:')
    for name, v in variants.items():
        d = {c: v[f'DCA AP11 {c}'] - full[f'DCA AP11 {c}'] for c in CLASSES}
        total = v['DCA AP11'] - full['DCA AP11']
        print(f'  {name:24s}' + '  '.join(f'{c} {d[c]:+.2f}' for c in CLASSES)
              + f'  cyclists {100 * d["Cyclist"] / 3 / total:.0f}% of {total:+.2f}')
    for name in ('w/o grid attention', 'w/o Doppler (Stage 2)'):
        v = variants[name]
        print(f'{name} minus the reproduced baseline, Moving AP11/AP40: '
              f'{v["Moving AP11"] - base["Moving AP11"]:+.2f}/'
              f'{v["Moving AP40"] - base["Moving AP40"]:+.2f}')

    u = band_mean(run_values(args.work_dirs, UNIFORM, args.labels))
    print('\nUniform pedestrian assignment threshold (one run), change from the full model:')
    print('  ' + '  '.join(f'{c} {u[c] - full[c]:+.2f}' + ('*' if abs(u[c] - full[c]) > spread[c]
                                                           else '') for c in COLUMNS))
    print('  EAA AP40 per class ' + '  '.join(
        f'{c} {u[f"EAA AP40 {c}"] - full[f"EAA AP40 {c}"]:+.2f}' for c in CLASSES)
        + '  | Moving AP40 per class ' + '  '.join(
        f'{c} {u[f"Moving AP40 {c}"] - full[f"Moving AP40 {c}"]:+.2f}' for c in CLASSES))


if __name__ == '__main__':
    main()
