"""Evaluate C2 checkpoints on all validation cross-writer same-glyph pairs."""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from .data import C2Dataset, load_slot_mask
from .model import C2Critic


@torch.no_grad()
def evaluate(metadata: Path, checkpoint: Path, output: Path, batch_size: int = 64) -> dict:
    device = torch.device("cuda")
    if not torch.cuda.is_available():
        raise RuntimeError("C2 pair evaluation requires CUDA")
    train = C2Dataset(metadata, "train")
    val = C2Dataset(metadata, "val")
    filtering = C2Dataset.configure_trainable_slots(train, val)
    slot_mask = load_slot_mask(train).to(device)
    state = torch.load(checkpoint, map_location="cpu", weights_only=False)
    model = C2Critic(slot_mask.shape[1], slot_mask.shape[0]).to(
        device, memory_format=torch.channels_last).eval()
    model.load_state_dict(state["model"], strict=True)
    loader = DataLoader(val, batch_size=batch_size, shuffle=False, num_workers=4,
                        pin_memory=True, persistent_workers=True)
    records = []
    for raw in loader:
        batch = {key: value.to(device, non_blocking=True) if isinstance(value, torch.Tensor)
                 else torch.as_tensor(value, device=device) for key, value in raw.items()}
        with torch.autocast("cuda", dtype=torch.bfloat16):
            outputs = model(batch["geom"].contiguous(memory_format=torch.channels_last),
                            batch["std_geom"].contiguous(memory_format=torch.channels_last),
                            batch["image"].contiguous(memory_format=torch.channels_last))
        for i in range(len(batch["writer_id"])):
            records.append({
                "script_slot": int(batch["script_id"][i]),
                "writer_slot": int(batch["writer_id"][i]),
                "character_id": int(batch["character_id"][i]),
                **{f"{branch}_logits": outputs[branch]["slot_logits"][i].float().cpu().tolist()
                   for branch in ("G", "T", "B")},
            })

    groups: dict[tuple[int, int], list[dict]] = defaultdict(list)
    for row in records:
        groups[(row["script_slot"], row["character_id"])].append(row)
    stats = {key: {"wins": 0, "decisions": 0} for key in ("G", "T", "B")}
    breakdown = defaultdict(lambda: {key: {"wins": 0, "decisions": 0} for key in stats})
    writer_pairs = defaultdict(lambda: {key: {"left_wins": 0, "left_decisions": 0,
                                              "right_wins": 0, "right_decisions": 0,
                                              "glyph_groups": 0} for key in stats})
    for (script, _character), rows in groups.items():
        by_writer: dict[int, list[dict]] = defaultdict(list)
        for row in rows:
            by_writer[row["writer_slot"]].append(row)
        for left_writer, right_writer in __import__("itertools").combinations(sorted(by_writer), 2):
            pair = writer_pairs[(script, left_writer, right_writer)]
            for branch in stats:
                left_logits = torch.tensor([row[f"{branch}_logits"] for row in by_writer[left_writer]]).mean(0)
                right_logits = torch.tensor([row[f"{branch}_logits"] for row in by_writer[right_writer]]).mean(0)
                left_win = int(left_logits[left_writer] > left_logits[right_writer])
                right_win = int(right_logits[right_writer] > right_logits[left_writer])
                stats[branch]["wins"] += left_win + right_win
                stats[branch]["decisions"] += 2
                breakdown[script][branch]["wins"] += left_win + right_win
                breakdown[script][branch]["decisions"] += 2
                pair[branch]["left_wins"] += left_win
                pair[branch]["left_decisions"] += 1
                pair[branch]["right_wins"] += right_win
                pair[branch]["right_decisions"] += 1
                pair[branch]["glyph_groups"] += 1
    result = {
        "checkpoint": str(checkpoint), "checkpoint_step": state["step"],
        "validation_rows": len(records), "cross_writer_glyph_groups": len(groups),
        "all_pairs": {branch: {**value, "accuracy": value["wins"] / value["decisions"]}
                      for branch, value in stats.items()},
        "by_script": {str(script): {branch: {**value, "accuracy": value["wins"] / value["decisions"]}
                                      for branch, value in branches.items()}
                      for script, branches in breakdown.items()},
        "by_writer_pair": [{"script_slot": script, "left_writer_slot": left,
                            "right_writer_slot": right,
                            **{branch: {**value,
                                       "balanced_accuracy": 0.5 * (
                                           value["left_wins"] / max(value["left_decisions"], 1) +
                                           value["right_wins"] / max(value["right_decisions"], 1))}
                               for branch, value in branches.items()}}
                           for (script, left, right), branches in sorted(writer_pairs.items())],
        "slot_filter": {key: value for key, value in filtering.items() if key != "excluded_rows"},
        "caveat": "Pairwise decisions reuse validation rows and are not independent. This is an expanded development evaluation, not generator admission.",
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False), flush=True)
    train.close()
    val.close()
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--metadata", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=64)
    args = parser.parse_args()
    evaluate(args.metadata, args.checkpoint, args.output, args.batch_size)


if __name__ == "__main__":
    main()
