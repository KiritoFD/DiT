import csv
import json
from pathlib import Path

from src.unet.io import Config


def load_config(path):
    config = Config(**json.loads(path.read_text()))
    config.validate()
    assert config.ckpt_every == 1000
    root = Path(config.data_csv).resolve().parent
    assert config.pair_fraction == 0 or (root.name == "clean7" and config.pair_fraction == .25)
    cache = json.loads((root / "cache_complete.json").read_text())
    counts = {"denoised_v1": 104779, "clean7": 102508}
    filtered = root.name in counts
    assert cache["rows"] == cache["encoded"] == (counts[root.name] if filtered else 124486)
    original = root / "train.csv"
    assert Path(cache["train_csv"]["path"]) == original and cache["train_csv"]["size"] == original.stat().st_size
    with (root / "corrections.csv").open() as stream:
        edits = {int(r["row"]): r for r in csv.DictReader(stream)}
    if filtered:
        assert Path(config.data_csv).resolve() == original
        original = root / "before_labels.csv"
    with original.open() as f, Path(config.data_csv).open() as g:
        for i, (old, new) in enumerate(zip(csv.DictReader(f), csv.DictReader(g), strict=True)):
            if i in edits:
                edit = edits.pop(i)
                assert old["img_id"] == edit["img_id"] and old["character"] == edit["before"]
                old.update(character=edit["after"], character_id=edit["new_id"])
            assert old == new, i
    assert not edits and i + 1 == cache["rows"]
    assert Path(cache["vae_path"]) == Path(config.vae_path).resolve()
    assert cache["scaling_factor"] == config.vae_scaling_factor
    assert cache["shift_factor"] == config.vae_shift_factor
    shards = sorted(Path(config.latent_shards_dir).resolve().glob("shard_*.npz"))
    assert sum(s["rows"] for s in cache["shards"]) == cache["encoded"]
    for shard, expected in zip(shards, cache["shards"], strict=True):
        assert str(shard) == expected["path"] and shard.stat().st_size == expected["size"]
    return config
