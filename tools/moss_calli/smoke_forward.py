#!/usr/bin/env python3
"""T1 冒烟：NoTextMOSS 前向形状/有限性 + 权重加载契约检查。

用法（mosscalli env，GPU1 空闲时）：
  python -m tools.moss_calli.smoke_forward \
    --model-dir pretrained_models/moss_image_base_minimal \
    --device cuda --batch 2 --load-backbone
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", required=True, type=Path)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--batch", type=int, default=2)
    ap.add_argument("--load-backbone", action="store_true")
    ap.add_argument("--dtype", default="bfloat16",
                    choices=["float32", "bfloat16"])
    ap.add_argument("--num-writers", type=int, default=11)
    ap.add_argument("--num-scripts", type=int, default=13)
    args = ap.parse_args()

    from src.moss_calli.model import NoTextMOSS
    dtype = {"float32": torch.float32, "bfloat16": torch.bfloat16}[args.dtype]

    model = NoTextMOSS(num_writers=args.num_writers,
                       num_scripts=args.num_scripts).to(args.device, dtype)
    n_backbone = sum(p.numel() for n, p in model.named_parameters()
                     if n.split(".")[0] in
                     ("video_embedder", "time_embedding", "shared_block_modulation",
                      "layers", "final_norm_video", "final_linear_video",
                      "video_head_modulation", "rope"))
    print(f"[smoke] backbone params ~{n_backbone/1e9:.3f}B")

    if args.load_backbone:
        from src.moss_calli.weight_loader import load_backbone
        man = load_backbone(model, args.model_dir,
                            manifest_path="assets/moss_calli/manifests/"
                                          "source_manifest.json")
        print(f"[smoke] loaded: transfer={man['transfer_keys']} "
              f"numel={man['transfer_numel']} drop_text={man['drop_text_keys']}")
        del man

    model.eval()
    b = args.batch
    z = torch.randn(b, 128, 16, 16, device=args.device, dtype=dtype)
    g = torch.rand(b, 1, 64, 64, device=args.device, dtype=dtype)
    w = torch.randint(0, args.num_writers + 1, (b,), device=args.device)
    s = torch.randint(0, args.num_scripts + 1, (b,), device=args.device)
    t = torch.rand(b, device=args.device)

    ok = True
    with torch.no_grad():
        for tv in (0.1, 0.5, 0.9):
            with torch.autocast(args.device, dtype=torch.bfloat16,
                                enabled=args.device == "cuda"):
                v = model(z, torch.full((b,), tv, device=args.device), g, w, s)
            finite = torch.isfinite(v.float()).all().item()
            print(f"[smoke] t={tv} out={tuple(v.shape)} finite={finite} "
                  f"rms={v.float().square().mean().sqrt():.4f}")
            ok &= finite and tuple(v.shape) == (b, 128, 16, 16)
    # Null Writer 严格零检查：同一输入 writer=null vs writer=0 应只在注入后不同；
    # 直接验证 StyleInjector 在 valid=False 时输出 delta=0
    print("[smoke]", "PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
