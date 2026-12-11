"""S4 runner for controlled slot-cell support sampling experiments."""
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from tools.style_matrix.runtime import train as runtime
from .sampler import make_sampler


def main():
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument('--spec', required=True)
    parser.add_argument('--resume', required=True)
    parser.add_argument('--stop', required=True, type=int)
    parser.add_argument('--run', required=True)
    args = parser.parse_args()
    spec = json.loads(Path(args.spec).read_text(encoding='utf-8'))
    alpha = float(spec['cell_support_alpha'])
    original_loader = runtime.loader

    def support_loader(config, train_args, logger, resume_start_step):
        if config.pair_fraction != 0:
            raise ValueError('Support sampler requires pair_fraction=0')
        dataset, _, dataloader, epochs, inline = original_loader(
            config, train_args, logger, resume_start_step)
        sampler = make_sampler(dataset.samples, config.batch, config.seed, alpha)
        draws = np.asarray(list(iter(sampler)))
        observed = defaultdict(int)
        slot_targets = defaultdict(float)
        for row in dataset.samples:
            slot_targets[f"{row['calligrapher']}/{row['script']}"] += float(row['sample_weight'])
        for index in draws:
            row = dataset.samples[int(index)]
            observed[f"{row['calligrapher']}/{row['script']}"] += 1
        report = dict(alpha=alpha, draws=len(draws), slot_targets=dict(slot_targets),
                      slot_observed={slot: count / len(draws)
                                     for slot, count in sorted(observed.items())},
                      expected_support_mix=getattr(sampler, 'expected_support_mix', None))
        if set(report['slot_targets']) != set(report['slot_observed']):
            raise ValueError('Sampler omitted a configured writer/script slot')
        if any(abs(report['slot_targets'][slot] - report['slot_observed'][slot]) > .005
               for slot in report['slot_targets']):
            raise ValueError(f'Slot allocation deviates from contract: {report}')
        run = Path(args.run)
        run.mkdir(parents=True, exist_ok=True)
        (run / 'support_sampler.json').write_text(
            json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
        logger.info('support sampler verified: %s', json.dumps(report, ensure_ascii=False))
        return dataset, sampler, dataloader, epochs, inline

    runtime.loader = support_loader
    import sys
    sys.argv = ['support_train', '--spec', args.spec, '--resume', args.resume,
                '--stop', str(args.stop), '--run', args.run]
    runtime.main()


if __name__ == '__main__':
    main()
