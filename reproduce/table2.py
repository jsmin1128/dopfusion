"""Table 2 and Section IV-B1: AP40 at the official and the stricter IoU thresholds on VoD."""
import argparse
import os.path as osp
import sys

sys.path.insert(0, osp.join(osp.dirname(osp.dirname(osp.abspath(__file__))), 'evaluation'))
from official_ap import VOD_CLASSES, mean_std, run_ap  # noqa: E402

DOPFUSION = ('dopfusion_vod_run1', 'dopfusion_vod_run2', 'dopfusion_vod_run3')
BASELINE = ('mssf_pp_vod_run1', 'mssf_pp_vod_run2', 'mssf_pp_vod_run3')
BAND = list(range(32, 41))
COLUMNS = [('Official', 'EAA', 'AP40'), ('Official', 'DCA', 'AP40'),
           ('Strict', 'EAA', 'AP40_strict'), ('Strict', 'DCA', 'AP40_strict')]


def checkpoints(work_dirs, runs):
    """All band checkpoints of the runs (27 for three runs)."""
    return [r for run in runs
            for r in run_ap('vod', osp.join(work_dirs, run, 'predictions'), BAND).values()]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--work-dirs', default='work_dirs')
    args = parser.parse_args()
    from mmdet3d.utils import register_all_modules
    register_all_modules(init_default_scope=True)

    models = {'MSSF-PP reproduction': checkpoints(args.work_dirs, BASELINE),
              'DopFusion': checkpoints(args.work_dirs, DOPFUSION)}
    print(f'AP40 on the VoD validation set, mean ± standard deviation over '
          f'{len(models["DopFusion"])} checkpoints')
    print(f'{"":22s}' + ''.join(f'{t + " " + r:>18s}' for t, r, _ in COLUMNS))
    for name, results in models.items():
        cells = []
        for _, region, ap in COLUMNS:
            mean, std = mean_std(r[region][ap]['mAP'] for r in results)
            cells.append(f'{mean:.2f} ± {std:.2f}')
        print(f'{name:22s}' + ''.join(f'{c:>18s}' for c in cells))

    def mean(results, region, ap, c):
        return mean_std(r[region][ap][c] for r in results)[0]

    print('\nDopFusion minus MSSF-PP reproduction, 27-checkpoint means')
    for _, region, ap in COLUMNS:
        diff = {c: mean(models['DopFusion'], region, ap, c)
                - mean(models['MSSF-PP reproduction'], region, ap, c)
                for c in VOD_CLASSES + ('mAP', )}
        print(f'  {region} {ap:11s} ' + '  '.join(f'{c} {d:+.2f}' for c, d in diff.items()))


if __name__ == '__main__':
    main()
