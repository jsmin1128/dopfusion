"""Table 7, Fig. 4 and Section IV-G: robustness of the margin over the baseline on VoD."""
import argparse
import os.path as osp
import statistics
import sys

sys.path.insert(0, osp.join(osp.dirname(osp.dirname(osp.abspath(__file__))), 'evaluation'))
from match_detections import load_records  # noqa: E402
from moving_ap import CLASSES, evaluate, per_frame  # noqa: E402
from official_ap import best_by_ap40_sum, run_ap  # noqa: E402

DOPFUSION = ('dopfusion_vod_run1', 'dopfusion_vod_run2', 'dopfusion_vod_run3')
BASELINE = ('mssf_pp_vod_run1', 'mssf_pp_vod_run2', 'mssf_pp_vod_run3')
SINGLE_SCAN = ('dopfusion_vod_single_scan', 'mssf_pp_vod_single_scan')
BAND = list(range(32, 41))
THRESHOLDS = (0.3, 0.4, 0.5, 0.6, 0.7)  # m/s
GRID_NODE = 0.6  # recall point of the 11-point grid discussed in Section IV-G


def mean(values):
    return statistics.mean(values)


class Run:
    """Official AP, Moving AP and the matcher records of the band checkpoints of one run."""

    def __init__(self, work_dirs, name, labels):
        root = osp.join(work_dirs, name, 'predictions')
        self.official = run_ap('vod', root, BAND)
        self.records = [load_records(osp.join(root, f'epoch_{e}'), labels) for e in BAND]
        self.moving = [evaluate(f)['EAA'] for f in self.records]

    def checkpoints(self):
        """Per checkpoint: the six entries of Table 7 and the per-class entries."""
        out = []
        for e, m in zip(BAND, self.moving):
            r = self.official[e]
            v = {'off EAA': r['EAA']['AP40']['mAP'], 'off DCA': r['DCA']['AP40']['mAP'],
                 'strict EAA': r['EAA']['AP40_strict']['mAP'],
                 'strict DCA': r['DCA']['AP40_strict']['mAP'],
                 'moving AP11': m['AP11']['mAP'], 'moving AP40': m['AP40']['mAP'],
                 'sum': r['EAA']['AP40']['mAP'] + r['DCA']['AP40']['mAP']}
            for c in CLASSES:
                v[f'off {c}'] = r['EAA']['AP40'][c]
                v[f'strict {c}'] = r['EAA']['AP40_strict'][c]
                v[f'moving {c}'] = m['AP40'][c]
            out.append(v)
        return out


ENTRIES = ('off EAA', 'off DCA', 'strict EAA', 'strict DCA', 'moving AP11', 'moving AP40')


def table_row(name, values):
    pairs = [values[i:i + 2] for i in range(0, 6, 2)]
    print(f'{name:28s}' + ''.join(f'{a:+8.2f}/{b:+.2f}' for a, b in pairs))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--work-dirs', default='work_dirs')
    parser.add_argument('--labels', default='data/vod_motion_labels')
    args = parser.parse_args()
    from mmdet3d.utils import register_all_modules
    register_all_modules(init_default_scope=True)

    ours_runs = [Run(args.work_dirs, r, args.labels) for r in DOPFUSION]
    base_runs = [Run(args.work_dirs, r, args.labels) for r in BASELINE]
    ours = [v for r in ours_runs for v in r.checkpoints()]
    base = [v for r in base_runs for v in r.checkpoints()]

    print('Table 7: DopFusion minus the reproduced baseline (AP points)')
    print(f'{"":28s}{"Off. AP40":>14s}{"Strict AP40":>14s}{"Moving AP":>14s}')
    best_o, best_b = max(ours, key=lambda v: v['sum']), max(base, key=lambda v: v['sum'])
    table_row('Best-of-27 pair', [best_o[k] - best_b[k] for k in ENTRIES])
    table_row('Mean, 27+27 checkpoints', [mean(v[k] for v in ours) - mean(v[k] for v in base)
                                          for k in ENTRIES])
    table_row('Adversarial extreme', [min(v[k] for v in ours) - max(v[k] for v in base)
                                      for k in ENTRIES])
    sweep = {11: [], 40: []}
    for theta in THRESHOLDS:
        for ap in (11, 40):
            o = mean(evaluate(f, theta=theta)['EAA'][f'AP{ap}']['mAP']
                     for r in ours_runs for f in r.records)
            b = mean(evaluate(f, theta=theta)['EAA'][f'AP{ap}']['mAP']
                     for r in base_runs for f in r.records)
            sweep[ap].append(o - b)
    print(f'{"Label-threshold sweep":28s}{"n/a":>14s}{"n/a":>14s}'
          f'{min(sweep[11]):+8.2f}/{min(sweep[40]):+.2f}  (smallest margin, '
          f'{THRESHOLDS[0]}-{THRESHOLDS[-1]} m/s)')
    per_class = [mean(v[f'{t} {c}'] for v in ours) - mean(v[f'{t} {c}'] for v in base)
                 for t in ('off', 'strict', 'moving') for c in CLASSES]
    print(f'{"Per class (P/C/C), AP40":28s}' + ''.join(
        '  ' + '/'.join(f'{x:+.1f}' for x in per_class[i:i + 3]) for i in range(0, 9, 3)))
    single = [Run(args.work_dirs, r, args.labels).checkpoints() for r in SINGLE_SCAN]
    table_row('Single scan, 9+9 checkpoints',
              [mean(v[k] for v in single[0]) - mean(v[k] for v in single[1]) for k in ENTRIES])
    for k in ('strict EAA', 'strict DCA'):
        ahead = sum(a[k] > b[k] for a in single[0] for b in single[1])
        print(f'  single scan, {k}: DopFusion ahead in {ahead} of 81 checkpoint pairs')

    print('\nBest-of-27 pair under the AP40-sum rule')
    for name, best, pool in (('MSSF-PP reproduction', best_b, base), ('DopFusion', best_o, ours)):
        std = [statistics.pstdev(v[k] for v in pool) for k in ('off EAA', 'off DCA')]
        print(f'  {name}: AP40 {best["off EAA"]:.2f}/{best["off DCA"]:.2f}, standard deviation '
              f'over its 27 checkpoints {std[0]:.2f}/{std[1]:.2f}')
    sel_o = next((r, e) for r in ours_runs for e, v in zip(BAND, r.checkpoints()) if v == best_o)
    sel_b = next((r, e) for r in base_runs for e, v in zip(BAND, r.checkpoints()) if v == best_b)
    ro, rb = sel_o[0].official[sel_o[1]], sel_b[0].official[sel_b[1]]
    print('  same pair under AP11: ' + '  '.join(
        f'{reg} {ro[reg]["AP11"]["mAP"] - rb[reg]["AP11"]["mAP"]:+.2f} ('
        + ', '.join(f'{c} {ro[reg]["AP11"][c] - rb[reg]["AP11"][c]:+.2f}' for c in CLASSES) + ')'
        for reg in ('EAA', 'DCA')))

    # Checkpoint selection within the reproduction run (official AP11).
    r1o, r1b = ours_runs[0].official, base_runs[0].official
    reported, base_sel = best_by_ap40_sum(r1o), best_by_ap40_sum(r1b)
    print(f'\nDopFusion epoch {reported} against every epoch of the first baseline run (AP11)')
    for reg in ('EAA', 'DCA'):
        top = max(r1b[e][reg]['AP11']['mAP'] for e in BAND)
        print(f'  {reg}: {r1o[reported][reg]["AP11"]["mAP"] - top:+.2f} above its per-metric '
              f'maximum, {r1o[reported][reg]["AP11"]["mAP"] - r1b[base_sel][reg]["AP11"]["mAP"]:+.2f}'
              f' above its AP40-sum selection (epoch {base_sel})')

    # Fig. 4 and the interpolation steps.
    print(f'\nFig. 4: first DopFusion run, epochs {BAND[0]}-{BAND[-1]}')
    print('epoch   EAA AP11  EAA AP40  DCA AP11  DCA AP40   corridor AP11 Ped/Cyc/Car')
    for e in BAND:
        r = r1o[e]
        print(f'{e:5d}  {r["EAA"]["AP11"]["mAP"]:9.2f} {r["EAA"]["AP40"]["mAP"]:9.2f} '
              f'{r["DCA"]["AP11"]["mAP"]:9.2f} {r["DCA"]["AP40"]["mAP"]:9.2f}   '
              + '/'.join(f'{r["DCA"]["AP11"][c]:.2f}' for c in CLASSES))
    for name, runs in (('DopFusion', ours_runs), ('MSSF-PP reproduction', base_runs)):
        print(f'{name}, corridor cyclist per run: AP11 range, AP40 range')
        for r in runs:
            a11 = [r.official[e]['DCA']['AP11']['Cyclist'] for e in BAND]
            a40 = [r.official[e]['DCA']['AP40']['Cyclist'] for e in BAND]
            print(f'  ' + ' '.join(f'{x:.2f}' for x in a11)
                  + f'  | AP11 {min(a11):.2f}-{max(a11):.2f}, AP40 span {max(a40) - min(a40):.2f}')
    all11 = [r.official[e]['DCA']['AP11']['Cyclist'] for r in ours_runs for e in BAND]
    all40 = [r.official[e]['DCA']['AP40']['Cyclist'] for r in ours_runs for e in BAND]
    print(f'  DopFusion, 27 checkpoints: corridor cyclist AP11 spans {max(all11) - min(all11):.2f}, '
          f'AP40 spans {max(all40) - min(all40):.2f}')
    print('Largest change of the car AP11 between adjacent epochs, with the AP40 change:')
    for name, runs in (('DopFusion', ours_runs), ('MSSF-PP reproduction', base_runs)):
        for r in runs:
            for reg in ('EAA', 'DCA'):
                steps = [(abs(r.official[b][reg]['AP11']['Car'] - r.official[a][reg]['AP11']['Car']),
                          abs(r.official[b][reg]['AP40']['Car'] - r.official[a][reg]['AP40']['Car']),
                          a, b) for a, b in zip(BAND, BAND[1:])]
                s11, s40, a, b = max(steps)
                print(f'  {name} run {runs.index(r) + 1} {reg}: epochs {a}-{b} AP11 {s11:.2f}, '
                      f'AP40 {s40:.2f}')

    # Seeds: band mean of each run.
    print('\nSeed pairings (band mean per run)')
    for k in ('strict EAA', 'strict DCA', 'off EAA', 'off DCA'):
        diffs = [mean(v[k] for v in o.checkpoints()) - mean(v[k] for v in b.checkpoints())
                 for o in ours_runs for b in base_runs]
        print(f'  AP40 {k}: DopFusion ahead in {sum(d > 0 for d in diffs)} of 9, '
              f'smallest margin {min(diffs):+.2f}')
    for name, runs in (('DopFusion', ours_runs), ('MSSF-PP reproduction', base_runs)):
        sel = [r.official[best_by_ap40_sum(r.official)] for r in runs]
        print(f'  {name}, AP40-sum selection per run, AP11: EAA '
              + ', '.join(f'{s["EAA"]["AP11"]["mAP"]:.2f}' for s in sel) + '; DCA '
              + ', '.join(f'{s["DCA"]["AP11"]["mAP"]:.2f}' for s in sel))

    # Matcher with every annotation as a positive against the official code.
    print('\nMatcher with every annotation as a positive against the official evaluation code')
    every = {id(r): [evaluate(f, None) for f in r.records] for r in ours_runs + base_runs}
    for reg in ('EAA', 'DCA'):
        for ap in ('AP11', 'AP40'):
            m_all = (mean(x[reg][ap]['mAP'] for r in ours_runs for x in every[id(r)])
                     - mean(x[reg][ap]['mAP'] for r in base_runs for x in every[id(r)]))
            m_off = (mean(r.official[e][reg][ap]['mAP'] for r in ours_runs for e in BAND)
                     - mean(r.official[e][reg][ap]['mAP'] for r in base_runs for e in BAND))
            print(f'  {reg} {ap}: margin {m_all:+.2f} with the matcher, {m_off:+.2f} official, '
                  f'difference {m_all - m_off:+.2f}')
    for ap in ('AP11', 'AP40'):
        d = [x['EAA'][ap]['Car'] - r.official[e]['EAA'][ap]['Car']
             for r in base_runs for e, x in zip(BAND, every[id(r)])]
        print(f'  baseline car class, matcher minus official, {ap}: spans {max(d) - min(d):.2f}')
    for name, runs in (('MSSF-PP reproduction', base_runs), ('DopFusion', ours_runs)):
        recall = []
        for r in runs:
            for frames in r.records:
                frs = per_frame(frames, 'EAA', None)
                tp = sum(rec[1] for f in frs for rec in f['Car']['records'])
                recall.append(tp / sum(f['Car']['n_gt'] for f in frs))
        print(f'  {name} car recall: median {statistics.median(recall):.3f}, below {GRID_NODE} in '
              f'{sum(x < GRID_NODE for x in recall)} of {len(recall)} checkpoints')


if __name__ == '__main__':
    main()
