"""Slot-preserving support-temperature sampler for S4 continuation pilots."""
import math
from collections import defaultdict

import torch
from torch.utils.data import Sampler

from tools.flux_full_v7.train import WeightedEpochSampler


class SlotCellPowerSampler(Sampler):
    """Keep slot mass fixed; sample cells with P(c|slot) proportional to n_c**alpha."""

    def __init__(self, rows, batch, seed, alpha):
        if not 0.0 < alpha <= 1.0:
            raise ValueError(f'Cell-power sampler requires 0 < alpha <= 1, got {alpha}')
        self.rows, self.seed, self.epoch = rows, int(seed), 0
        self.count = 1000 * int(batch)
        grouped = defaultdict(lambda: defaultdict(list))
        slot_mass = defaultdict(float)
        for index, row in enumerate(rows):
            slot = (row['calligrapher'], row['script'])
            cell = row['character']
            weight = float(row['sample_weight'])
            if not math.isfinite(weight) or weight <= 0:
                raise ValueError(f'Invalid row sample_weight at row {index}: {weight}')
            grouped[slot][cell].append(index)
            slot_mass[slot] += weight

        self.slots = sorted(grouped)
        masses = torch.tensor([slot_mass[s] for s in self.slots], dtype=torch.float64)
        self.slot_probs = masses / masses.sum()
        self.slot_cells = []
        self.cell_probs = []
        self.cell_offsets = []
        self.cell_lengths = []
        self.cell_rows = []
        for slot in self.slots:
            cells = sorted(grouped[slot])
            indices = [grouped[slot][cell] for cell in cells]
            lengths = torch.tensor([len(x) for x in indices], dtype=torch.long)
            self.slot_cells.append(cells)
            self.cell_probs.append(lengths.to(torch.float64).pow(alpha) /
                                   lengths.to(torch.float64).pow(alpha).sum())
            offsets = torch.tensor([0] + lengths.cumsum(0)[:-1].tolist(), dtype=torch.long)
            self.cell_offsets.append(offsets)
            self.cell_lengths.append(lengths)
            flat_rows = torch.tensor([i for cell_rows in indices for i in cell_rows],
                                     dtype=torch.long)
            self.cell_rows.append(flat_rows)
        self.slot_targets = {f'{w}/{s}': float(self.slot_probs[i])
                             for i, (w, s) in enumerate(self.slots)}
        self.alpha = float(alpha)
        self.expected_support_mix = {}
        for slot_i, slot in enumerate(self.slots):
            mix = defaultdict(float)
            for cell_i, cell in enumerate(self.slot_cells[slot_i]):
                count = int(self.cell_lengths[slot_i][cell_i])
                band = 'singleton' if count == 1 else '2-4' if count <= 4 else '5+'
                mix[band] += float(self.slot_probs[slot_i] * self.cell_probs[slot_i][cell_i])
            self.expected_support_mix[f'{slot[0]}/{slot[1]}'] = dict(sorted(mix.items()))

    def set_epoch(self, epoch):
        self.epoch = int(epoch)

    def __len__(self):
        return self.count

    def __iter__(self):
        generator = torch.Generator().manual_seed(self.seed + self.epoch * 1000003)
        slot_draws = torch.multinomial(self.slot_probs, self.count, replacement=True,
                                       generator=generator)
        output = torch.empty(self.count, dtype=torch.long)
        for slot_i in range(len(self.slots)):
            positions = torch.nonzero(slot_draws == slot_i, as_tuple=False).flatten()
            if not len(positions):
                continue
            cell_draws = torch.multinomial(self.cell_probs[slot_i], len(positions),
                                           replacement=True, generator=generator)
            lengths = self.cell_lengths[slot_i][cell_draws]
            offsets = self.cell_offsets[slot_i][cell_draws]
            within_cell = torch.floor(torch.rand(len(positions), generator=generator) *
                                      lengths).to(torch.long)
            output[positions] = self.cell_rows[slot_i][offsets + within_cell]
        return iter(output.tolist())


def make_sampler(rows, batch, seed, alpha):
    """Use the exact legacy sampler for control and hierarchical sampling for treatment."""
    if float(alpha) == 1.0:
        return WeightedEpochSampler(rows, batch, seed)
    return SlotCellPowerSampler(rows, batch, seed, float(alpha))
