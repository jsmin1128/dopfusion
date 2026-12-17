"""Parameter counts and inference time of DopFusion, its first stage alone and the baseline (Section IV-B1)."""
import argparse
import copy
import statistics
import time

import torch
from mmengine.config import Config
from mmengine.runner import Runner

from mmdet3d.registry import MODELS
from mmdet3d.utils import register_all_modules
from predict_checkpoints import load_weights

WARMUP = 50


def build(config, checkpoint, stage1_only=False):
    cfg = Config.fromfile(config)
    model = MODELS.build(cfg.model)
    missing, _ = load_weights(model, checkpoint)
    assert not missing, missing[:3]
    if stage1_only:
        model.stage2_head = None
    loader_cfg = copy.deepcopy(cfg.test_dataloader)
    loader_cfg.batch_size = 1
    loader_cfg.num_workers = 0
    loader_cfg.persistent_workers = False
    return model.cuda().eval(), Runner.build_dataloader(loader_cfg)


# Batch 1, model.test_step between CUDA synchronizations; data loading and the first
# WARMUP frames of each pass are excluded.
def time_pass(model, loader):
    """Mean time per frame in ms."""
    times = []
    with torch.no_grad():
        for i, batch in enumerate(loader):
            torch.cuda.synchronize()
            start = time.perf_counter()
            model.test_step(batch)
            torch.cuda.synchronize()
            if i >= WARMUP:
                times.append((time.perf_counter() - start) * 1000.0)
    return statistics.fmean(times)


def count_parameters(model):
    stage2 = sum(p.numel() for p in model.stage2_head.parameters())
    total = sum(p.numel() for p in model.parameters())
    return total, stage2


def measure(config, checkpoint, baseline_config, baseline_checkpoint):
    full = build(config, checkpoint)
    total, stage2 = count_parameters(full[0])
    print(f'parameters: {total / 1e6:.1f}M in total, {stage2 / 1e6:.2f}M in the second stage, '
          f'{(total - stage2) / 1e6:.1f}M in the first stage')
    models = {'DopFusion': full,
              'DopFusion, first stage alone': build(config, checkpoint, True),
              'baseline': build(baseline_config, baseline_checkpoint)}
    # One session, two rounds in opposite order.
    names = list(models)
    ms = {n: [] for n in names}
    for order in (names, names[::-1]):
        for n in order:
            ms[n].append(time_pass(*models[n]))
            print(f'  {n}: {ms[n][-1]:.1f} ms')
    mean = {n: statistics.fmean(v) for n, v in ms.items()}
    for n in names:
        print(f'{n}: {mean[n]:.1f} ms per frame, {1000 / mean[n]:.1f} FPS '
              f'(rounds differ by {max(ms[n]) - min(ms[n]):.1f} ms)')
    refine = mean['DopFusion'] - mean['DopFusion, first stage alone']
    print(f'second stage: {refine:.1f} ms, {100 * refine / mean["DopFusion"]:.1f}% of the '
          'inference time per frame')


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('config')
    parser.add_argument('checkpoint')
    parser.add_argument('baseline_config')
    parser.add_argument('baseline_checkpoint')
    args = parser.parse_args()
    register_all_modules(init_default_scope=True)
    measure(args.config, args.checkpoint, args.baseline_config, args.baseline_checkpoint)


if __name__ == '__main__':
    main()
