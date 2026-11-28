"""Isolated entry point: matrix trainer with the uniform pure-clean CSV sampler."""
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Sampler

from tools.style_matrix.runtime import train as runtime

OUT = Path('/root/Workspace/DiT/assets/top8_pure_clean_20261129')


class WeightedEpochSampler(Sampler):
    def __init__(self, rows, batch, seed):
        self.rows, self.seed, self.epoch = rows, seed, 0
        self.count = 1000 * batch
        self.weights = torch.tensor([float(r['sample_weight']) for r in rows], dtype=torch.float64)
        assert torch.isfinite(self.weights).all() and (self.weights > 0).all()
        self.weights /= self.weights.sum()

    def set_epoch(self, epoch):
        self.epoch = epoch

    def __len__(self):
        return self.count

    def __iter__(self):
        generator = torch.Generator().manual_seed(self.seed + self.epoch * 1000003)
        return iter(torch.multinomial(self.weights, self.count, replacement=True,
                                      generator=generator).tolist())


def main():
    original_loader = runtime.loader

    def uniform_loader(config, args, logger, resume_start_step):
        assert config.pair_fraction == 0
        result = original_loader(config, args, logger, resume_start_step)
        dataset, _, dataloader, epochs, inline = result
        sampler = WeightedEpochSampler(dataset.samples, config.batch, config.seed)
        ids = np.asarray(list(iter(sampler)))
        observed = defaultdict(int)
        for i in ids:
            row = dataset.samples[int(i)]
            observed[row['dataset_group']] += 1
        report = {k: v / len(ids) for k, v in observed.items()}
        logger.info('pure-clean sampler mix: %s', json.dumps(report))
        return dataset, sampler, dataloader, epochs, inline

    runtime.loader = uniform_loader
    runtime.main()


if __name__ == '__main__':
    main()
