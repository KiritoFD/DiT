"""Fixed manifests, writer-balanced hard batches and conservative pixel transforms."""
from collections import defaultdict
import csv
import math
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps
import torch
from torch.nn import functional as F
from torch.utils.data import Dataset, Sampler


class WriterDataset(Dataset):
    def __init__(self, manifest, seed=90, training=False, vae_probability=0., require_vae=False):
        with Path(manifest).open(encoding="utf-8-sig", newline="") as stream:
            self.rows = list(csv.DictReader(stream))
        if not self.rows:
            raise ValueError(f"Empty panel: {manifest}")
        fields = self.rows[0].keys()
        required = {"img_id", "image_path", "writer_id", "script_id", "character", "source_group", "domain", "invert_polarity"}
        if required - set(fields):
            raise ValueError(f"Manifest missing fields: {sorted(required - set(fields))}")
        self.rng = np.random.default_rng(seed)
        self.training = training
        self.vae_probability = vae_probability
        self.require_vae = require_vae
        if require_vae:
            if "vae_image_path" not in fields or any(not r["vae_image_path"] or not Path(r["vae_image_path"]).is_file() for r in self.rows):
                raise FileNotFoundError("VAE augmentation requires a complete frozen vae_image_path cache")
        self.labels = np.array([int(r["writer_id"]) for r in self.rows], dtype=np.int64)
        assert set(self.labels) == set(range(8))
        self.groups = defaultdict(list)
        for index, row in enumerate(self.rows):
            self.groups[(int(row["script_id"]), row["character"], int(row["writer_id"]))].append(index)

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        path = row["image_path"]
        vae_key = "vae_image_path"
        if self.training and self.require_vae and self.rng.random() < self.vae_probability:
            path = row[vae_key]
        with Image.open(path) as image:
            image = image.convert("L")
            polarity = row["invert_polarity"]
            if polarity == "1" and path == row["image_path"]:
                image = ImageOps.invert(image)
            image = image.resize((256, 256), Image.Resampling.LANCZOS)
            pixels = np.asarray(image, dtype=np.uint8).copy()
        x = torch.from_numpy(pixels).float().div_(127.5).sub_(1.).unsqueeze(0)
        if self.training:
            angle = float(self.rng.uniform(-3, 3))
            tx, ty = self.rng.uniform(-4, 4, 2)
            sx = float(self.rng.uniform(.95, 1.05))
            theta = math.radians(angle)
            matrix = x.new_tensor([[sx * math.cos(theta), -sx * math.sin(theta), tx / 128],
                                   [sx * math.sin(theta), sx * math.cos(theta), ty / 128]])
            grid = F.affine_grid(matrix.unsqueeze(0), (1, 1, 256, 256), align_corners=False)
            x = F.grid_sample((x - 1).unsqueeze(0), grid, mode="bilinear", padding_mode="zeros", align_corners=False).squeeze(0) + 1
            if self.rng.random() < .35:
                x = (x * self.rng.uniform(.95, 1.05) + self.rng.uniform(-.025, .025)).clamp(-1, 1)
        return x, self.labels[index], index


class BalancedHardSampler(Sampler):
    def __init__(self, dataset, batch, steps, seed):
        self.dataset, self.batch, self.steps, self.seed = dataset, batch, steps, seed

    def __len__(self):
        return self.steps * self.batch

    def __iter__(self):
        rng = np.random.default_rng(self.seed)
        rows, groups = self.dataset.rows, self.dataset.groups
        cells = self._cells(groups)
        common = [(s, c, w) for (s, c), writers in cells.items() if len(writers) >= 2 for w in writers]
        output = []
        for _ in range(self.steps):
            batch = []
            for script, char, writer in common:
                pool = groups[(script, char, writer)]
                batch.append(int(rng.choice(pool)))
                rivals = cells[(script, char)]
                other = int(rng.choice([w for w in rivals if w != writer]))
                batch.append(int(rng.choice(groups[(script, char, other)])))
                if len(batch) >= self.batch:
                    break
            while len(batch) < self.batch:
                for writer in rng.permutation(8):
                    pool = np.flatnonzero(self.dataset.labels == writer)
                    batch.append(int(rng.choice(pool)))
                    if len(batch) == self.batch:
                        break
            output.extend(rng.permutation(batch).tolist())
        return iter(output)

    @staticmethod
    def _cells(groups):
        cells = defaultdict(dict)
        for script, char, writer in groups:
            cells[(script, char)][writer] = True
        return cells


def triplet_loss(features, labels, rows, indices, margin=.2):
    row_batch = [rows[int(i)] for i in indices]
    positives = [[a['writer_id'] == b['writer_id'] and a['script_id'] == b['script_id']
                  and a['character'] != b['character'] and a['source_group'] != b['source_group']
                  for b in row_batch] for a in row_batch]
    negatives = [[a['writer_id'] != b['writer_id'] and a['script_id'] == b['script_id']
                  and a['character'] == b['character'] for b in row_batch] for a in row_batch]
    valid = [any(p) and any(n) for p, n in zip(positives, negatives)]
    count = sum(valid)
    if not count:
        return features.sum() * 0, 0
    pos = torch.tensor(positives, device=features.device)
    neg = torch.tensor(negatives, device=features.device)
    keep = torch.tensor(valid, device=features.device)
    similarities = features.float() @ features.float().T
    hardest_positive = similarities.masked_fill(~pos, float('inf')).min(1).values
    hardest_negative = similarities.masked_fill(~neg, -float('inf')).max(1).values
    return (margin + hardest_negative[keep] - hardest_positive[keep]).clamp_min(0).mean(), count
