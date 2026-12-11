"""Build deterministic production-weighted train and heldout panels for checkpoint evaluation."""
import csv
import hashlib
import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path("/root/Workspace/DiT")
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools.posttrain_1203.supervision.datasets import WeightedPairEpochSampler

BASE = ROOT / "assets/flux-full"
OUT = BASE / "final_random_eval_20261206"
TRAIN = BASE / "train.csv"
WEIGHTED = BASE / "train_weighted_50k.csv"
HELDOUT = ROOT / "assets/remote96_eval_20261121/eval/eval_test200.csv"
TRAIN_DRAWS = 200
NOISE_REPLICATES = 2
SEED = 20261206


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read_rows(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def slot(row):
    return row["calligrapher"], row["script"]


def main():
    train_rows = read_rows(TRAIN)
    weighted_rows = read_rows(WEIGHTED)
    heldout_rows = read_rows(HELDOUT)
    if len(train_rows) != 124486 or len(weighted_rows) != len(train_rows) or len(heldout_rows) != 200:
        raise ValueError(f"Unexpected source sizes: train={len(train_rows)}, weighted={len(weighted_rows)}, heldout={len(heldout_rows)}")
    train_ids = {int(row["img_id"]) for row in train_rows}
    weighted_by_id = {int(row["img_id"]): float(row["sample_weight"]) for row in weighted_rows}
    if train_ids != set(weighted_by_id) or abs(sum(weighted_by_id.values()) - 1.0) > 1e-6:
        raise ValueError("Train and weighted CSV identities/probabilities disagree")
    if train_ids & {int(row["img_id"]) for row in heldout_rows}:
        raise ValueError("Heldout IDs overlap full-clean training IDs")

    production_sampler = WeightedPairEpochSampler(weighted_rows, batch=512, seed=90, pair_fraction=0.25, epoch_steps=1000)
    sampler_id_counts = Counter(int(weighted_rows[index]["img_id"]) for index in production_sampler)
    sampler_mass = {int(row["img_id"]): count / sum(sampler_id_counts.values())
                    for row in weighted_rows for count in [sampler_id_counts[int(row["img_id"])]]}
    if abs(sum(sampler_mass.values()) - 1.0) > 1e-9:
        raise ValueError("Simulated production sampler mass does not sum to one")

    train_slots = defaultdict(list)
    slot_mass = defaultdict(float)
    for row in train_rows:
        train_slots[slot(row)].append(row)
        slot_mass[slot(row)] += sampler_mass[int(row["img_id"])]
    heldout_slots = defaultdict(list)
    unsupported = []
    for row in heldout_rows:
        if slot(row) in train_slots:
            heldout_slots[slot(row)].append(row)
        else:
            unsupported.append(row)
    supported_mass = sum(slot_mass[key] for key in heldout_slots)
    if supported_mass <= 0:
        raise ValueError("No validation rows in supported training slots")
    rng = random.Random(SEED)
    train_draws = rng.choices(train_rows, weights=[sampler_mass[int(row["img_id"])] for row in train_rows], k=TRAIN_DRAWS)

    def make_panel(draws, name, base_id, kind):
        output = []
        counts = Counter(slot(row) for row in draws)
        for draw_index, source in enumerate(draws):
            source_id = int(source["img_id"])
            image_path = Path(source["image_path"])
            if not image_path.is_absolute():
                image_path = ROOT / image_path
            if not image_path.is_file():
                raise FileNotFoundError(image_path)
            for replicate in range(NOISE_REPLICATES):
                row = dict(source)
                row["image_path"] = str(image_path)
                row["source_img_id"] = str(source_id)
                row["draw_index"] = str(draw_index)
                row["noise_replicate"] = str(replicate)
                row["eval_noise_seed"] = str(700000000000 + draw_index * 1009 + replicate * 1000003)
                row["img_id"] = str(base_id + draw_index * NOISE_REPLICATES + replicate)
                if kind == "train_sampler":
                    row["eval_weight"] = f"{1 / len(draws) / NOISE_REPLICATES:.12g}"
                    row["source_sample_weight"] = str(weighted_by_id[source_id])
                elif kind == "heldout_supported":
                    mass = slot_mass[slot(source)] / supported_mass / len(heldout_slots[slot(source)]) / NOISE_REPLICATES
                    row["eval_weight"] = f"{mass:.12g}"
                elif kind == "heldout_unsupported":
                    row["eval_weight"] = f"{1 / len(draws) / NOISE_REPLICATES:.12g}"
                else:
                    row["eval_weight"] = f"{1 / len(draws) / NOISE_REPLICATES:.12g}"
                output.append(row)
        if len({int(row["img_id"]) for row in output}) != len(output):
            raise ValueError(f"Duplicate synthetic IDs in {name}")
        path = OUT / f"{name}.csv"
        fields = list(dict.fromkeys(key for row in output for key in row))
        with path.open("w", encoding="utf-8-sig", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=fields)
            writer.writeheader()
            writer.writerows(output)
        return {
            "path": str(path),
            "sha256": sha256(path),
            "rows": len(output),
            "source_draws": len(draws),
            "noise_replicates_per_draw": NOISE_REPLICATES,
            "unique_source_images": len({int(row["img_id"]) for row in draws}),
            "slot_draw_counts": {f"{writer}/{script}": count for (writer, script), count in sorted(counts.items())},
        }

    OUT.mkdir(parents=True, exist_ok=True)
    supported_draws = [row for key in sorted(heldout_slots) for row in heldout_slots[key]]
    unsupported_draws = unsupported
    panels = {
        "train_sampler": make_panel(train_draws, "train_sampler_400", 2000000000, "train_sampler"),
        "heldout_supported": make_panel(supported_draws, "heldout_supported_308", 3000000000, "heldout_supported"),
        "heldout_unsupported": make_panel(unsupported_draws, "heldout_unsupported_92", 4000000000, "heldout_unsupported"),
    }
    manifest = {
        "seed": SEED,
        "train_draws": TRAIN_DRAWS,
        "noise_replicates_per_draw": NOISE_REPLICATES,
        "train_csv": str(TRAIN),
        "train_csv_sha256": sha256(TRAIN),
        "weighted_train_csv": str(WEIGHTED),
        "weighted_train_csv_sha256": sha256(WEIGHTED),
        "heldout_source_csv": str(HELDOUT),
        "heldout_source_csv_sha256": sha256(HELDOUT),
        "train_heldout_img_id_overlap": 0,
        "heldout_source_rows": len(heldout_rows),
        "heldout_supported_rows": len(supported_draws),
        "heldout_unsupported_rows": len(unsupported),
        "heldout_unsupported_slots": dict(Counter(f"{row['calligrapher']}/{row['script']}" for row in unsupported)),
        "heldout_supported_slot_target_mass": {f"{writer}/{script}": slot_mass[(writer, script)] / supported_mass
                                               for writer, script in sorted(heldout_slots)},
        "heldout_sampling": "all 154 supported heldout rows, two Gaussian noises per row, row weights match production slot distribution and uniform within slot",
        "heldout_unsupported_sampling": "all 46 OOD/untrained-slot heldout rows, two noises, reported separately; no production claim",
        "train_sampling": "200 draws with replacement using empirical distribution of WeightedPairEpochSampler(batch512, pair_fraction=.25, seed90) over a 200,000-index simulated epoch",
        "noise": "Two deterministic Gaussian noise seeds per draw; identical across checkpoint candidates",
        "panels": panels,
    }
    (OUT / "panels_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(manifest, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
