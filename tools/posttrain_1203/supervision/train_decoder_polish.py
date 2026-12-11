"""Candidate 4: Frozen U-Net + ink-calibrated crispness VAE Decoder fine-tuning under Top8 SF/SHIFT contract."""
import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

_REPO_ROOT = Path(__file__).resolve().parents[3]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from src.unet.io import checkpoint_config
from tools.posttrain_1203.supervision.datasets import DecoderPolishDataset
from tools.posttrain_1203.supervision.losses import decoder_polish_loss

TRAINABLE_PREFIXES = (
    "decoder.up_blocks.2.",
    "decoder.up_blocks.3.",
    "decoder.conv_norm_out.",
    "decoder.conv_out.",
)


def configure_trainable_decoder_tail(vae):
    """Freeze encoder, post_quant_conv, mid_block, and early decoder stages; keep last 2 up_blocks + head."""
    vae.requires_grad_(False)
    trainable = []
    for name, param in vae.named_parameters():
        if any(name.startswith(prefix) for prefix in TRAINABLE_PREFIXES):
            param.requires_grad_(True)
            trainable.append(param)
    if not trainable:
        raise ValueError("No trainable parameters matched decoder tail prefixes")
    return trainable


def frozen_vae_hash(vae) -> str:
    digest = hashlib.sha256()
    for name, tensor in sorted(vae.state_dict().items()):
        if not any(name.startswith(prefix) for prefix in TRAINABLE_PREFIXES):
            digest.update(name.encode("utf-8"))
            digest.update(tensor.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--parent", required=True, type=Path, help="Parent 100k checkpoint (.pt)")
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--steps", type=int, default=1500)
    parser.add_argument("--save-every", type=int, default=3000)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--accum", type=int, default=4)
    parser.add_argument("--lr", type=float, default=1e-5)
    parser.add_argument("--w-crisp", type=float, default=0.05)
    parser.add_argument("--w-ink", type=float, default=0.5)
    parser.add_argument("--seed", type=int, default=90)
    args = parser.parse_args(argv)

    from diffusers import AutoencoderKL
    import lpips

    ck = torch.load(args.parent, map_location="cpu", weights_only=False)
    cfg = checkpoint_config(ck)
    del ck

    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    if (out / "identity.json").exists():
        raise FileExistsError(f"Decoder polish directory already initialized: {out}")

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    vae = AutoencoderKL.from_pretrained(cfg.vae_path, local_files_only=True).cuda().eval()
    params = configure_trainable_decoder_tail(vae)
    vae.decoder.train()
    base_hash = frozen_vae_hash(vae)

    sf = float(cfg.vae_scaling_factor)
    shift = float(cfg.vae_shift_factor)
    dataset = DecoderPolishDataset(Path(cfg.data_csv), Path(cfg.latent_shards_dir))
    loader = DataLoader(dataset, batch_size=args.batch, shuffle=True, num_workers=4,
                        pin_memory=True, drop_last=True)
    perceptual = lpips.LPIPS(net="vgg", verbose=False).cuda().eval().requires_grad_(False)
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.0)

    identity = dict(
        arm="decoder_polish_last2",
        parent_checkpoint=str(args.parent),
        vae_path=str(cfg.vae_path),
        vae_scaling_factor=sf,
        vae_shift_factor=shift,
        frozen_sha256=base_hash,
        trainable_prefixes=list(TRAINABLE_PREFIXES),
        trainable_params=sum(p.numel() for p in params),
        steps=args.steps,
        batch=args.batch,
        accum=args.accum,
        lr=args.lr,
        w_crisp=args.w_crisp,
        w_ink=args.w_ink,
        seed=args.seed,
    )
    (out / "identity.json").write_text(json.dumps(identity, indent=2), encoding="utf-8")

    stream = iter(loader)
    started = time.monotonic()
    log_f = (out / "metrics.jsonl").open("a", buffering=1, encoding="utf-8")

    for step_idx in range(1, args.steps + 1):
        opt.zero_grad(set_to_none=True)
        agg = []
        for _ in range(args.accum):
            try:
                batch = next(stream)
            except StopIteration:
                stream = iter(loader)
                batch = next(stream)
            z = batch["latent"].cuda(non_blocking=True).float()
            target = batch["target"].cuda(non_blocking=True).float()
            decoded = vae.decode(z / sf + shift).sample
            loss, stats = decoder_polish_loss(
                decoded, target, perceptual_fn=perceptual,
                w_l1=1.0, w_lpips=1.0, w_crisp=args.w_crisp, w_ink=args.w_ink,
            )
            if not torch.isfinite(loss):
                raise FloatingPointError("Nonfinite decoder polish loss")
            (loss / args.accum).backward()
            agg.append(stats)

        grad = torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
        opt.step()
        if step_idx == 1 or step_idx % 25 == 0 or step_idx == args.steps:
            torch.cuda.synchronize()
            rec = dict(
                step=step_idx,
                seconds=round(time.monotonic() - started, 2),
                grad_norm=float(grad),
                **{k: float(np.mean([s[k] for s in agg])) for k in agg[0]},
            )
            log_f.write(json.dumps(rec) + "\n")
            print(json.dumps(rec), flush=True)

        if args.save_every > 0 and (step_idx % args.save_every == 0) and step_idx < args.steps:
            assert frozen_vae_hash(vae) == base_hash, "Frozen VAE parameters mutated!"
            dest_m = out / f"vae_{step_idx:07d}"
            vae.eval()
            vae.save_pretrained(dest_m, safe_serialization=True)
            vae.decoder.train()

    assert frozen_vae_hash(vae) == base_hash, "Frozen VAE parameters mutated!"
    dest = out / f"vae_{args.steps:07d}"
    vae.eval()
    vae.save_pretrained(dest, safe_serialization=True)
    (out / "contract_check.json").write_text(
        json.dumps(dict(step=args.steps, frozen_hash_equal=True, vae_dir=str(dest)), indent=2),
        encoding="utf-8",
    )
    log_f.close()


if __name__ == "__main__":
    main()
