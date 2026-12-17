"""Table 3 and Section IV-B2: TJ4DRadSet test split, moderate AP40."""
import argparse
import os.path as osp
import sys

sys.path.insert(0, osp.join(osp.dirname(osp.dirname(osp.abspath(__file__))), 'evaluation'))
from official_ap import TJ4D_CLASSES, checkpoint_ap, mean_std, run_ap  # noqa: E402

BAND = list(range(32, 41))
RUNS = {'MSSF-PP released weights': 'mssf_pp_tj4d_released',
        'MSSF-PP retrained, 5 channels': 'mssf_pp_tj4d_5ch',
        'MSSF-PP retrained, 7 channels': 'mssf_pp_tj4d_7ch',
        'DopFusion': 'dopfusion_tj4d',
        'DopFusion, raw radial velocity zeroed': 'dopfusion_tj4d_raw_doppler_zeroed'}
BASELINE = 'MSSF-PP retrained, 5 channels'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--work-dirs', default='work_dirs')
    args = parser.parse_args()
    from mmdet3d.utils import register_all_modules
    register_all_modules(init_default_scope=True)

    final = BAND[-1]
    released = RUNS['MSSF-PP released weights']
    released_ap = checkpoint_ap(
        'tj4d', osp.join(args.work_dirs, released, 'predictions', f'epoch_{final}'))
    band = {name: run_ap('tj4d', osp.join(args.work_dirs, run, 'predictions'), BAND)
            for name, run in RUNS.items() if run != released}
    at_final = {'MSSF-PP released weights': released_ap}
    at_final.update({name: per_epoch[final] for name, per_epoch in band.items()})

    print(f'Final epoch ({final}), released weights as given')
    print(f'{"":40s}' + ''.join(f'{"3D " + c[:3]:>9s}' for c in TJ4D_CLASSES)
          + f'{"3D mAP":>9s}{"BEV mAP":>9s}')
    for name, r in at_final.items():
        print(f'{name:40s}' + ''.join(f'{r["3D"][c]:9.2f}' for c in TJ4D_CLASSES)
              + f'{r["3D"]["mAP"]:9.2f}{r["BEV"]["mAP"]:9.2f}')

    print(f'\nEpochs {BAND[0]}-{final}, mean ± standard deviation')
    for name, per_epoch in band.items():
        cells = [mean_std(r[m]['mAP'] for r in per_epoch.values()) for m in ('3D', 'BEV')]
        print(f'{name:40s}' + ''.join(f'{m:9.2f} ± {s:.2f}' for m, s in cells))

    def margins(a, b):
        return '  '.join(f'{m} {a[m]["mAP"] - b[m]["mAP"]:+.2f}' for m in ('3D', 'BEV'))

    ours, base = at_final['DopFusion'], at_final[BASELINE]
    print(f'\nDopFusion minus the 5-channel baseline, epoch {final}: {margins(ours, base)}')
    print('  per class (3D): ' + '  '.join(
        f'{c} {ours["3D"][c] - base["3D"][c]:+.2f}' for c in TJ4D_CLASSES))
    band_mean = {name: {m: {'mAP': mean_std(r[m]['mAP'] for r in per_epoch.values())[0]}
                        for m in ('3D', 'BEV')} for name, per_epoch in band.items()}
    print(f'DopFusion minus the 5-channel baseline, band means: '
          f'{margins(band_mean["DopFusion"], band_mean[BASELINE])}')
    print(f'DopFusion minus the released weights: {margins(ours, released_ap)}')
    for name in ('DopFusion', 'DopFusion, raw radial velocity zeroed'):
        ahead = sum(a['3D']['mAP'] > b['3D']['mAP'] for a in band[name].values()
                    for b in band[BASELINE].values())
        print(f'{name} ahead of the 5-channel baseline in {ahead} of '
              f'{len(BAND) ** 2} checkpoint pairs (3D mAP)')


if __name__ == '__main__':
    main()
