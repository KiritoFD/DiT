"""Train the source-held-out S4 writer classifier with optional metric ranking."""
import argparse
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader

from tools.writer_classifier.config import load_config, publish_checkpoint, recipe, write_json
from tools.writer_classifier.data import BalancedHardSampler, WriterDataset, triplet_loss
from tools.writer_classifier.model import WriterClassifier


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', required=True, type=Path)
    parser.add_argument('--max-steps', type=int, default=0)
    parser.add_argument('--rank-weight', type=float, default=-1.)
    args = parser.parse_args()
    cfg = load_config(args.config)
    random.seed(cfg.seed); np.random.seed(cfg.seed); torch.manual_seed(cfg.seed); torch.cuda.manual_seed_all(cfg.seed)
    root = Path(cfg.manifest_dir); out = Path(cfg.output); out.mkdir(parents=True, exist_ok=True)
    train = WriterDataset(root / 'train.csv', cfg.seed, True, cfg.vae_probability, cfg.require_vae_augmentation)
    val = WriterDataset(root / 'val_source.csv')
    train_counts = np.bincount(train.labels, minlength=8)
    val_counts = np.bincount(val.labels, minlength=8)
    mask = json.loads((root / 'protocol.json').read_text(encoding='utf-8'))['writer_script_mask']
    active = np.array(mask).astype(bool).any(axis=0)
    if min(train_counts[active]) < cfg.min_writer_examples or np.count_nonzero(val_counts[active]) < active.sum():
        raise ValueError(f'Source-disjoint support gate failed: train={train_counts.tolist()}, val_source={val_counts.tolist()}, active={active.tolist()}')
    steps = cfg.steps_per_epoch or max(1, len(train) // cfg.batch)
    sampler = BalancedHardSampler(train, cfg.batch, steps, cfg.seed)
    loader = DataLoader(train, batch_size=cfg.batch, sampler=sampler, num_workers=cfg.workers,
                        pin_memory=True, drop_last=True, persistent_workers=cfg.workers > 0)
    validation = DataLoader(val, batch_size=cfg.microbatch, shuffle=False, num_workers=cfg.workers,
                            pin_memory=True)
    model = WriterClassifier(cfg.num_writers, cfg.feature_dim).cuda().train().to(memory_format=torch.channels_last)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay, fused=True)
    steps_total = args.max_steps or cfg.epochs * steps
    warmup = cfg.warmup_epochs * steps
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda step: min((step + 1) / max(warmup, 1), 1.)
        if warmup and step < warmup else cfg.min_lr / cfg.lr + (1 - cfg.min_lr / cfg.lr) *
        .5 * (1 + np.cos(np.pi * min((step - warmup) / max(steps_total - warmup, 1), 1))))
    rank_weight = cfg.rank_weight if args.rank_weight < 0 else args.rank_weight
    best, stale, global_step, started = float('inf'), 0, 0, time.monotonic()
    log = out / 'train.jsonl'; stream = log.open('a', encoding='utf-8', buffering=1)
    import hashlib
    write_json(out / 'config.json', dict(config=recipe(cfg), train_manifest=str(root / 'train.csv'),
               train_sha256=hashlib.sha256((root / 'train.csv').read_bytes()).hexdigest(),
               rank_weight=rank_weight, max_steps=args.max_steps))
    while global_step < steps_total and stale < cfg.early_stopping:
        for x, y, indices in loader:
            global_step += 1
            x = x.cuda(non_blocking=True).to(memory_format=torch.channels_last)
            y = y.cuda(non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            ce_total = torch.zeros((), device='cuda'); rank_total = torch.zeros_like(ce_total); valid_total = 0
            for begin in range(0, len(x), cfg.microbatch):
                end = begin + cfg.microbatch
                with torch.autocast('cuda', dtype=torch.bfloat16):
                    logits, features = model(x[begin:end], True)
                    ce = F.cross_entropy(logits.float(), y[begin:end])
                    rank, valid = triplet_loss(features, y[begin:end], train.rows, indices[begin:end], cfg.rank_margin)
                    loss = (ce + rank_weight * rank) * (end - begin) / len(x)
                loss.backward(); ce_total += ce.detach() * (end - begin) / len(x)
                rank_total += rank.detach() * (end - begin) / len(x); valid_total += valid
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
            optimizer.step(); scheduler.step()
            if global_step % cfg.log_every == 0 or global_step == 1:
                torch.cuda.synchronize(); elapsed = time.monotonic() - started
                row = dict(step=global_step, epoch=global_step / steps, ce=float(ce_total),
                           rank=float(rank_total), valid_triplets=valid_total,
                           steps_per_s=global_step / elapsed, peak_GiB=torch.cuda.max_memory_allocated() / 2**30,
                           eta_s=max(0, steps_total - global_step) * elapsed / global_step)
                stream.write(json.dumps(row) + '\n'); print(json.dumps(row), flush=True)
            if global_step % steps == 0 or global_step == steps_total:
                model.eval(); correct = np.zeros(cfg.num_writers); count = np.zeros(cfg.num_writers); val_loss = 0.
                with torch.inference_mode():
                    for vx, vy, _ in validation:
                        with torch.autocast('cuda', dtype=torch.bfloat16):
                            scores = model(vx.cuda(non_blocking=True).to(memory_format=torch.channels_last))
                        vy = vy.cuda(non_blocking=True); val_loss += float(F.cross_entropy(scores.float(), vy)) * len(vy)
                        pred = scores.argmax(1)
                        for writer in range(cfg.num_writers):
                            mask = vy == writer; correct[writer] += int((pred[mask] == vy[mask]).sum()); count[writer] += int(mask.sum())
                if not np.all(count[active]):
                    raise ValueError(f'Validation missed active writer: {count.tolist()}')
                score = float(np.mean((correct / count)[active]))
                state = dict(model=model.state_dict(), optimizer=optimizer.state_dict(), epoch=global_step // steps,
                             step=global_step, best_macro_accuracy=score, config=recipe(cfg), writer_ids=list(range(8)))
                publish_checkpoint(out / 'last.pt', state)
                stale = stale + 1 if val_loss / len(val) >= best else 0
                if val_loss / len(val) < best:
                    best = val_loss / len(val); publish_checkpoint(out / 'best.pt', state)
                print(json.dumps(dict(validation_macro_accuracy=score, per_writer=(correct / count).tolist(),
                                      validation_loss=val_loss / len(val), stale=stale)), flush=True)
                model.train()
            if global_step >= steps_total or stale >= cfg.early_stopping: break
    stream.close()


if __name__ == '__main__':
    main()
