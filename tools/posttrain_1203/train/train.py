"""Single-objective adapter; reuse the matrix trainer and legacy sampler."""
import argparse
import json
from dataclasses import replace
from pathlib import Path
import sys
import torch

from tools.style_matrix.runtime import train as runtime
from tools.flux_full_v7.train import WeightedEpochSampler
from tools.posttrain_1203.foreground import ForegroundDataset
from tools.posttrain_1203.train.config import TrainConfig


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', required=True)
    parser.add_argument('--resume')
    args = parser.parse_args()
    config = TrainConfig(**json.loads(Path(args.config).read_text()))
    if args.resume:
        config = replace(config, resume=args.resume)
    if config.foreground_strength < 0 or not config.foreground_cache or config.stop != 103000:
        raise ValueError('Provide a foreground cache and nonnegative strength')
    source = torch.load(config.resume, map_location='cpu', weights_only=False)
    parent = json.loads(Path(config.spec).read_text())['continues_identity']
    arm_identity = json.loads(Path(config.spec).read_text())['identity']
    if source['train_steps'] == 100000:
        if source['matrix_identity'] != parent:
            raise ValueError('Treatment must fork from the exact published 100k parent identity')
    elif source.get('study_identity') != arm_identity:
        raise ValueError('Resume checkpoint belongs to another training arm')
    if not source['scheduler']['_last_lr'] or source['scheduler']['last_epoch'] != source['train_steps']:
        raise ValueError('Resume checkpoint lacks aligned scheduler state')
    expected_run = json.loads(Path(config.spec).read_text())['config']['output']
    if str(Path(expected_run)) != str(Path(config.run)):
        raise ValueError('Train config run directory disagrees with sealed spec')
    del source
    original = runtime.loader

    def loader(cfg, train_args, logger, resume_start_step):
        if cfg.pair_fraction != 0:
            raise ValueError('Keep the parent pair_fraction=0 sampling contract')
        dataset, _, batches, epochs, inline = original(cfg, train_args, logger, resume_start_step)
        dataset = ForegroundDataset(dataset, config.foreground_cache, config.foreground_strength)
        sampler = WeightedEpochSampler(dataset.samples, cfg.batch, cfg.seed)
        return dataset, sampler, batches, epochs, inline

    runtime.loader = loader
    sys.argv = ['foreground_fm', '--spec', config.spec, '--resume', config.resume,
                '--stop', str(config.stop), '--run', config.run]
    runtime.main()


if __name__ == '__main__':
    main()
