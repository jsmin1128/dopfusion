"""Table 1 and Section IV-B1: DopFusion and the reproduced MSSF-PP on the VoD validation set."""
import argparse
import os.path as osp
import sys

REPO = osp.dirname(osp.dirname(osp.abspath(__file__)))
sys.path.insert(0, osp.join(REPO, 'evaluation'))
from official_ap import VOD_CLASSES, best_by_ap40_sum, get, mean_std, run_ap  # noqa: E402

DOPFUSION = ('dopfusion_vod_run1', 'dopfusion_vod_run2', 'dopfusion_vod_run3')
BASELINE = ('mssf_pp_vod_run1', 'mssf_pp_vod_run2', 'mssf_pp_vod_run3')
BAND = list(range(32, 41))
COLUMNS = [(region, c) for region in ('EAA', 'DCA') for c in VOD_CLASSES + ('mAP', )]


def band_ap(work_dirs, runs):
    return [run_ap('vod', osp.join(work_dirs, run, 'predictions'), BAND) for run in runs]


def print_row(name, cells):
    print(f'{name:36s}' + ''.join(f'{c:>15s}' for c in cells))


def checkpoint_row(name, result):
    print_row(name, [f'{result[r]["AP11"][c]:.2f}' for r, c in COLUMNS])


def band_row(name, per_run):
    results = [r for per_epoch in per_run for r in per_epoch.values()]
    cells = []
    for r, c in COLUMNS:
        mean, std = mean_std(x[r]['AP11'][c] for x in results)
        cells.append(f'{mean:.2f} ± {std:.2f}' if c == 'mAP' else f'{mean:.2f}')
    print_row(name, cells)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--work-dirs', default='work_dirs')
    parser.add_argument('--fps', action='store_true',
                        help='also count parameters and time the models (GPU)')
    args = parser.parse_args()
    from mmdet3d.utils import register_all_modules
    register_all_modules(init_default_scope=True)

    ours = band_ap(args.work_dirs, DOPFUSION)
    base = band_ap(args.work_dirs, BASELINE)
    final = BAND[-1]
    reported = best_by_ap40_sum(ours[0])
    base_selected = best_by_ap40_sum(base[0])

    print('AP11 on the VoD validation set')
    print_row('', [f'{r} {c[:3]}' for r, c in COLUMNS])
    checkpoint_row(f'MSSF-PP reproduction, epoch {final}', base[0][final])
    checkpoint_row(f'MSSF-PP reproduction, epoch {base_selected}', base[0][base_selected])
    band_row('MSSF-PP reproduction, band mean', base)
    checkpoint_row(f'DopFusion, epoch {reported}', ours[0][reported])
    band_row('DopFusion, band mean', ours)
    print(f'\nEpochs {reported} (DopFusion) and {base_selected} (MSSF-PP) have the highest '
          f'EAA AP40 + DCA AP40 of epochs {BAND[0]}-{final} of the first run.')
    print(f'Band means: {len(BAND)} epochs x {len(DOPFUSION)} runs per model.')

    print(f'\nDopFusion epoch {reported} minus MSSF-PP reproduction epoch {final} (AP11)')
    for region in ('EAA', 'DCA'):
        diff = {c: ours[0][reported][region]['AP11'][c] - base[0][final][region]['AP11'][c]
                for c in VOD_CLASSES + ('mAP', )}
        print(f'  {region}: ' + '  '.join(f'{c} {d:+.2f}' for c, d in diff.items()))

    if args.fps:
        from fps_and_params import measure
        print()
        measure(osp.join(REPO, 'configs/dopfusion/dopfusion_vod.py'),
                osp.join(args.work_dirs, DOPFUSION[0], f'epoch_{reported}.pth'),
                osp.join(REPO, 'configs/mssf_pp/mssf_pp_vod.py'),
                osp.join(args.work_dirs, BASELINE[0], f'epoch_{final}.pth'))


if __name__ == '__main__':
    main()
