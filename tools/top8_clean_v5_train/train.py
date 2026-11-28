"""Isolated entry point: original matrix trainer with exact CSV-weighted sampling."""
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Sampler

from tools.style_matrix.runtime import train as runtime
from .prepare import OUT, sha, save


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

    def weighted_loader(config, args, logger, resume_start_step):
        assert config.pair_fraction == 0, 'Pair sampler would dilute requested group weights'
        result = original_loader(config, args, logger, resume_start_step)
        dataset, _, dataloader, epochs, inline = result
        audit = json.loads((OUT / 'cache_complete.json').read_text())
        assert sha(Path(config.data_csv)) == audit['train_csv_sha256']
        assert len(dataset.samples) == audit['rows']
        sampler = WeightedEpochSampler(dataset.samples, config.batch, config.seed)
        # One deterministic epoch checks the actual sampling path and group proportions.
        ids = np.asarray(list(iter(sampler)))
        observed, expected = defaultdict(int), defaultdict(float)
        for i, r in enumerate(dataset.samples):
            expected[r['calligrapher'] + '/' + r['script']] += float(sampler.weights[i])
        for i in ids:
            r = dataset.samples[int(i)]
            observed[r['calligrapher'] + '/' + r['script']] += 1
        report = {k: dict(target=v, observed=observed[k] / len(ids)) for k, v in expected.items()}
        assert all(abs(v['target'] - v['observed']) < .005 for v in report.values())
        save(OUT / 'sampler_verified.json', dict(draws=len(ids), slots=report))
        logger.info('CSV weighted sampler verified: %s', json.dumps(report, ensure_ascii=False))
        return dataset, sampler, dataloader, epochs, inline

    runtime.loader = weighted_loader
    runtime.main()


if __name__ == '__main__':
    main()
