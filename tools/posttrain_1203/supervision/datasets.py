"""Datasets and deterministic weighted/paired samplers for Stage-1/2 supervisions."""
import csv
import json
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
from PIL import Image
import torch
from torch.utils.data import Dataset, Sampler


class WeightedPairEpochSampler(Sampler):
    """Epoch sampler yielding adjacent cross-writer same-(script, char) pairs followed by weighted draws.

    Matches `tools/flux_full_v7/train.py::WeightedEpochSampler` when pair_fraction=0, and aligns
    the first `2 * int(batch * pair_fraction / 2)` items per batch with `tools/style_matrix/velocity_pair.py`.
    """

    def __init__(self, rows: List[dict], batch: int, seed: int, pair_fraction: float = 0.0, epoch_steps: int = 1000):
        self.rows = rows
        self.batch = int(batch)
        self.seed = int(seed)
        self.pair_fraction = float(pair_fraction)
        self.epoch = 0
        self.count = int(epoch_steps) * self.batch
        self.weights = torch.tensor([float(r["sample_weight"]) for r in rows], dtype=torch.float64)
        if not torch.isfinite(self.weights).all() or not (self.weights > 0).all():
            raise ValueError("Sampler weights must be finite and positive")
        self.weights /= self.weights.sum()

        self.pair_slots = 2 * int(self.batch * self.pair_fraction / 2)
        self.pair_groups: List[Dict[str, List[int]]] = []
        self.pair_weights = None
        if self.pair_slots > 0:
            by_cs = defaultdict(lambda: defaultdict(list))
            for idx, r in enumerate(rows):
                by_cs[(r["character"], r["script"])][r["calligrapher"]].append(idx)
            group_weights = []
            for cs, wmap in sorted(by_cs.items()):
                if len(wmap) >= 2:
                    self.pair_groups.append(dict(wmap))
                    w_sum = sum(float(rows[i]["sample_weight"]) for idxs in wmap.values() for i in idxs)
                    group_weights.append(w_sum)
            if not self.pair_groups:
                raise ValueError("No same-(character, script) cross-writer pairs found for pair_fraction > 0")
            pw = torch.tensor(group_weights, dtype=torch.float64)
            self.pair_weights = pw / pw.sum()

    def set_epoch(self, epoch: int):
        self.epoch = int(epoch)

    def __len__(self) -> int:
        return self.count

    def __iter__(self):
        gen = torch.Generator().manual_seed(self.seed + self.epoch * 1000003)
        if self.pair_slots == 0:
            return iter(torch.multinomial(self.weights, self.count, replacement=True, generator=gen).tolist())

        n_batches = self.count // self.batch
        n_pairs_per_batch = self.pair_slots // 2
        total_pairs = n_batches * n_pairs_per_batch
        n_rest = self.count - 2 * total_pairs

        chosen_groups = torch.multinomial(self.pair_weights, total_pairs, replacement=True, generator=gen).tolist()
        rest_draws = torch.multinomial(self.weights, n_rest, replacement=True, generator=gen).tolist()

        # Pre-generate random uniforms for writer/item selection deterministically.
        r_vals = torch.rand(total_pairs * 4, generator=gen).tolist()
        out = []
        rest_per_batch = self.batch - self.pair_slots
        p_idx = 0
        r_cursor = 0
        rest_cursor = 0
        for _ in range(n_batches):
            for _p in range(n_pairs_per_batch):
                wmap = self.pair_groups[chosen_groups[p_idx]]
                p_idx += 1
                writers = list(wmap.keys())
                w1_idx = int(r_vals[r_cursor] * len(writers)) % len(writers)
                w2_idx = (w1_idx + 1 + int(r_vals[r_cursor + 1] * (len(writers) - 1))) % len(writers)
                list1 = wmap[writers[w1_idx]]
                list2 = wmap[writers[w2_idx]]
                i1 = list1[int(r_vals[r_cursor + 2] * len(list1)) % len(list1)]
                i2 = list2[int(r_vals[r_cursor + 3] * len(list2)) % len(list2)]
                r_cursor += 4
                out.extend((i1, i2))
            out.extend(rest_draws[rest_cursor: rest_cursor + rest_per_batch])
            rest_cursor += rest_per_batch
        return iter(out)


class DecoderPolishDataset(Dataset):
    """Paired (posterior-mode latent, 256px RGB [-1, 1]) dataset built from train CSV & latent shards."""

    def __init__(self, csv_path: Path, shards_dir: Path, max_rows: Optional[int] = None):
        with Path(csv_path).open(encoding="utf-8-sig", newline="") as stream:
            rows = list(csv.DictReader(stream))
        if max_rows is not None:
            rows = rows[: int(max_rows)]
        by_id = {int(r["img_id"]): r for r in rows}
        wanted = set(by_id)
        latents = {}
        ordered_rows = []
        for shard_path in sorted(Path(shards_dir).glob("shard_*.npz")):
            with np.load(shard_path, allow_pickle=False) as shard:
                ids = shard["img_ids"]
                names = shard["names"]
                arr = shard["latents"]
                for i, iid_raw in enumerate(ids):
                    iid = int(iid_raw)
                    if iid not in wanted:
                        continue
                    row = by_id[iid]
                    if str(names[i]) != Path(row["image_path"]).name:
                        raise ValueError(f"Latent/CSV basename mismatch for img_id={iid}")
                    latents[iid] = arr[i].astype(np.float32)
                    ordered_rows.append(row)
                    if len(latents) == len(wanted):
                        break
            if len(latents) == len(wanted):
                break
        if len(latents) != len(wanted):
            raise ValueError(f"Missing latents: found {len(latents)} / {len(wanted)}")
        self.rows = ordered_rows
        self.latents = np.stack([latents[int(r["img_id"])] for r in self.rows])

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx: int) -> dict:
        row = self.rows[idx]
        with Image.open(row["image_path"]) as im:
            rgb = np.asarray(im.convert("RGB").resize((256, 256), Image.Resampling.BICUBIC), dtype=np.float32)
        target = torch.from_numpy(rgb.transpose(2, 0, 1).copy()) / 127.5 - 1.0
        return dict(
            img_id=int(row["img_id"]),
            latent=torch.from_numpy(self.latents[idx].copy()),
            target=target,
        )


class FlowDPOPairDataset(Dataset):
    """Dataset of pre-scored same-condition (winner_z0, loser_z0, glyph, writer, script) DPO tuples."""

    def __init__(self, manifest_pt: Path, std_store=None):
        payload = torch.load(manifest_pt, map_location="cpu", weights_only=True)
        self.z_w = payload["z_winner"].float()
        self.z_l = payload["z_loser"].float()
        self.writer = payload["writer"].long()
        self.script = payload["script"].long()
        if "glyph" in payload:
            self.glyph = payload["glyph"].float()
        elif std_store is not None and "std_keys" in payload:
            self.glyph = torch.stack([std_store.get(int(s), str(c)) for s, c in payload["std_keys"]])
        else:
            raise ValueError("FlowDPOPairDataset requires 'glyph' tensor or 'std_keys' + std_store")

    def __len__(self) -> int:
        return self.z_w.shape[0]

    def __getitem__(self, idx: int) -> dict:
        return dict(
            z_w=self.z_w[idx],
            z_l=self.z_l[idx],
            glyph=self.glyph[idx],
            writer=self.writer[idx],
            script=self.script[idx],
        )


def load_gt_rgb_by_ids(csv_path: Path) -> Dict[int, str]:
    with Path(csv_path).open(encoding="utf-8-sig", newline="") as stream:
        return {int(r["img_id"]): r["image_path"] for r in csv.DictReader(stream)}
