"""S4 runner with a deterministic, CSV-weighted epoch sampler."""
import json
from collections import defaultdict

import numpy as np
import torch
from torch.utils.data import Sampler

from tools.style_matrix.runtime import train as runtime


class WeightedEpochSampler(Sampler):
    def __init__(self, rows, batch, seed):
        self.rows, self.seed, self.epoch = rows, seed, 0
        self.count = 1000 * batch
        self.weights = torch.tensor([float(row['sample_weight']) for row in rows],
                                    dtype=torch.float64)
        if not torch.isfinite(self.weights).all() or not (self.weights > 0).all():
            raise ValueError('Sampler weights must be finite and positive')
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

    def weighted_loader(config, args, logger, resume_start_step):
        if config.pair_fraction != 0:
            raise ValueError('Slot-weighted S4 requires pair_fraction=0')
        dataset, _, dataloader, epochs, inline = original_loader(
            config, args, logger, resume_start_step)
        sampler = WeightedEpochSampler(dataset.samples, config.batch, config.seed)
        draw = np.asarray(list(iter(sampler)))
        observed = defaultdict(int)
        for index in draw:
            row = dataset.samples[int(index)]
            observed[f"{row['calligrapher']}/{row['script']}"] += 1
        report = {slot: count / len(draw) for slot, count in sorted(observed.items())}
        logger.info('slot-weighted sampler mix (%d draws): %s', len(draw),
                    json.dumps(report, ensure_ascii=False))
        return dataset, sampler, dataloader, epochs, inline

    runtime.loader = weighted_loader
    runtime.main()


if __name__ == '__main__':
    main()
