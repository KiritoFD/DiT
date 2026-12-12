"""Fixed-budget 2x2 Xingshu ablation. Run from the DiT checkout."""
import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from tools.pred_bias.train.config import Config
from tools.pred_bias.train.panel import schedule, split
from tools.single_trunk_critic.model import SingleTrunkCritic


@torch.compile
def objective(logits, attrs, target, writers, chars, weight):
    # Preserve Wave2's within-image rival loss. Evaluation fixes the writer across images.
    pairs = (chars[:, None] == chars) & (writers[:, None] != writers)
    rivals = logits[:, writers].masked_fill(~pairs, -torch.inf).amax(1)
    positive = logits.gather(1, writers[:, None]).flatten()
    valid = pairs.any(1)
    rank = F.softplus(0.3 + rivals - positive).masked_fill(~valid, 0).sum() / valid.sum().clamp_min(1)
    return F.cross_entropy(logits, writers) + 0.2 * rank + weight * F.smooth_l1_loss(attrs, target)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True, type=Path)
    cfg = Config(**json.loads(parser.parse_args().config.read_text()))
    assert cfg.batch_size == 64 and cfg.steps % cfg.log_every == 0
    root, cache = Path(cfg.output), Path(cfg.cache)
    root.mkdir(parents=True, exist_ok=False)
    (root / "config.json").write_text(json.dumps(vars(cfg), indent=2))
    assert cfg.study in ("geometry", "source", "mixed")
    views = Path("runs/pred_bias_1212/glyph/views")
    excluded = set(map(int, json.loads((views / "rejects.json").read_text()))) if cfg.study != "geometry" else set()
    panel = split(cache, cfg.master, excluded)
    np.savez(root / "panel.npz", **panel)
    n, ids = panel["n"], panel["ids"]
    print("train/test", n, len(ids) - n, panel["titles"], flush=True)
    meta = json.loads((cache / "metadata.json").read_text())
    assert meta["complete"] and meta["channels"] == ["I", "S", "U_tilde", "V_tilde", "D"]
    assert meta["zero_point"] == [0]*5 and meta["scale"] == [1/127]*5
    fields = np.memmap(cache / meta["mmap_path"], dtype=np.int8, mode="r", shape=tuple(meta["shape"]))
    flux = torch.from_numpy(fields[ids]).cuda()
    arms = {k: flux for k in ("I", "IA", "F", "FA")}
    tests = {"scores": flux}
    if cfg.study != "geometry":
        raw = np.load(views / "raw.npy", mmap_mode="r")[ids]
        ink = np.rint((1 - raw.astype(np.float32) / 255) * 127).astype(np.int8)
        tests = {"flux": flux[:, :1], "raw": torch.from_numpy(ink[:, None]).cuda()}
        arms = tests
    attrs = torch.from_numpy(np.load(cache / meta["attrs_path"])[ids]).cuda()
    attrs = (attrs - attrs[:n].mean(0)) / attrs[:n].std(0, unbiased=False).clamp_min(1e-4)
    slots = np.searchsorted([1, 4, 5, 7], panel["writers"])
    writers = torch.tensor(slots, device="cuda")
    chars = torch.tensor(np.unique(panel["chars"], return_inverse=True)[1], device="cuda")
    seed = cfg.seed
    indices = schedule(slots[:n], panel["chars"][:n], cfg, seed)
    batches = torch.from_numpy(indices).cuda()
    digest = hashlib.sha256(indices.tobytes()).hexdigest()
    inputs = batches
    if cfg.study == "mixed":
        # Draw source independently from row sampling, leaving labels and pair order unchanged.
        raw_view = np.random.default_rng([seed, 1]).integers(2, size=indices.shape)
        inputs = batches + torch.from_numpy(raw_view).cuda() * n
        arms = {"mixed": torch.cat([tests["flux"][:n], tests["raw"][:n]])}
        print("raw exposures", int(raw_view.sum()), "of", raw_view.size, flush=True)
    for arm, x in arms.items():
        torch.manual_seed(seed)
        model = SingleTrunkCritic(4).to("cuda", memory_format=torch.channels_last)
        opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay, fused=True)
        scale = torch.tensor([1] + [int(arm.startswith("F"))]*4, device="cuda").view(1, 5, 1, 1) / 127
        weight = torch.tensor(0.25 if arm.endswith("A") else 0., device="cuda")
        total = torch.zeros((), device="cuda")
        start = time.monotonic()
        for step, (idx, image_idx) in enumerate(zip(batches.unbind(), inputs.unbind(), strict=True), 1):
            opt.zero_grad(set_to_none=True)
            batch = (x[image_idx] * scale).contiguous(memory_format=torch.channels_last)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                out = model(batch)
            loss = objective(out["writer_logits"].float(), out["attrs"].float(), attrs[idx],
                             writers[idx], chars[idx], weight)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            total += loss.detach()
            if step % cfg.log_every == 0:
                avg = total.item() / cfg.log_every
                assert np.isfinite(avg)
                print(seed, arm, step, avg, time.monotonic() - start, flush=True)
                total.zero_()
        folder = root / f"{seed}_{arm}"
        folder.mkdir()
        model.eval()
        torch.save(dict(model=model.state_dict(), seed=seed, arm=arm, steps=cfg.steps,
                        schedule_sha256=digest), folder / "final.pt")
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
            for name, view in tests.items():
                scores = []
                for b in view[n:].split(cfg.batch_size):
                    features = (b * scale).contiguous(memory_format=torch.channels_last)
                    scores.append(model(features)["writer_logits"].float())
                z = torch.cat(scores)
                assert torch.isfinite(z).all()
                np.save(folder / f"{name}.npy", z.cpu().numpy())
        print("saved", folder, digest, torch.cuda.max_memory_allocated() / 2**20, flush=True)


if __name__ == "__main__":
    main()
