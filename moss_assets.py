#!/usr/bin/env python3
"""MOSS-Image-Base 精准下载与核验（docs/Moss/MOSS_CALLI_IMPLEMENTATION.md §2）。

只下载 DiT 主干分片 + FLUX.2 VAE + 配置/参考代码，绝不下载 text_encoder/、
tokenizer/、assets/ 或 SFT 版。transformer 分片内部混有 text_embedder.* 张量，
由加载侧白名单剔除（见 src/moss_calli/weight_loader.py）。

用法：
    python moss_assets.py inspect  --root pretrained_models/moss_image_base_minimal
    python moss_assets.py download --root pretrained_models/moss_image_base_minimal
    python moss_assets.py verify   --root pretrained_models/moss_image_base_minimal [--sha256]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

REPO_ID = "OpenMOSS-Team/MOSS-Image-Base"

# 精确文件清单（相对 repo 根）。text_encoder/、tokenizer/、assets/ 故意缺席。
REQUIRED_FILES = [
    "transformer/config.json",
    "transformer/diffusion_pytorch_model.safetensors.index.json",
    "transformer/diffusion_pytorch_model-00001-of-00003.safetensors",
    "transformer/diffusion_pytorch_model-00002-of-00003.safetensors",
    "transformer/diffusion_pytorch_model-00003-of-00003.safetensors",
    "vae/config.json",
    "vae/diffusion_pytorch_model.safetensors",
    "pipeline_moss_image.py",
    "scheduler/scheduler_config.json",
    "LICENSE",
]
FORBIDDEN_DIRS = ["text_encoder", "tokenizer", "assets"]


def _sha256_file(path: Path, chunk: int = 1 << 22) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def _hf():
    from huggingface_hub import HfApi
    return HfApi()


def cmd_inspect(root: Path) -> int:
    api = _hf()
    info = api.repo_info(REPO_ID, repo_type="model")
    sha = info.sha
    print(f"repo={REPO_ID} revision={sha}")
    siblings = {s.rfilename: (s.size or -1) for s in info.siblings}
    total = 0
    print(f"{'file':<64} {'size':>12}")
    for rel in REQUIRED_FILES:
        sz = siblings.get(rel, -1)
        total += max(sz, 0)
        print(f"{rel:<64} {sz:>12}")
    missing = [r for r in REQUIRED_FILES if r not in siblings]
    if missing:
        print("MISSING on hub:", missing, file=sys.stderr)
        return 1
    print(f"total ~{total/1e9:.2f} GB (decimal)")
    print(f"revision_sha={sha}")
    return 0


def cmd_download(root: Path) -> int:
    from huggingface_hub import snapshot_download

    api = _hf()
    sha = api.repo_info(REPO_ID, repo_type="model").sha
    print(f"pinning revision={sha}")
    root.mkdir(parents=True, exist_ok=True)

    # 只允许白名单文件落地；hf download 按精确文件列表拉取。
    local = Path(
        snapshot_download(
            REPO_ID,
            revision=sha,
            allow_patterns=REQUIRED_FILES,
            local_dir=str(root),
        )
    )
    manifest = {
        "repo_id": REPO_ID,
        "revision": sha,
        "local_dir": str(root),
        "files": REQUIRED_FILES,
    }
    (root / "asset_source.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"downloaded -> {local}")
    return cmd_verify(root, sha256=False)


def cmd_verify(root: Path, sha256: bool = False) -> int:
    ok = True
    for d in FORBIDDEN_DIRS:
        if (root / d).exists():
            print(f"ERROR: forbidden dir present: {d}", file=sys.stderr)
            ok = False
    for rel in REQUIRED_FILES:
        p = root / rel
        if not p.exists():
            print(f"ERROR missing: {rel}", file=sys.stderr)
            ok = False
            continue
        print(f"  ok {rel} {p.stat().st_size} bytes")
    if not ok:
        return 1

    # safetensors key 审计：index 与分片一致；text_embedder.* 必须在源分片中
    # 可见（由加载侧剔除），VAE BN 必须 128 维。
    try:
        from safetensors import safe_open
    except ImportError:
        print("WARN: safetensors not installed, skip tensor audit", file=sys.stderr)
        return 0

    idx_path = root / "transformer/diffusion_pytorch_model.safetensors.index.json"
    index = json.loads(idx_path.read_text())
    weight_map = index["weight_map"]
    shard_keys = {}
    for shard in sorted(set(weight_map.values())):
        sp = root / "transformer" / shard
        with safe_open(str(sp), framework="pt") as f:
            keys = set(f.keys())
        shard_keys[shard] = keys
    all_keys = set().union(*shard_keys.values())
    mapped = set(weight_map.keys())
    if all_keys != mapped:
        print(f"ERROR: shard keys != weight_map "
              f"(only-shard={len(all_keys-mapped)} only-map={len(mapped-all_keys)})",
              file=sys.stderr)
        ok = False

    required_prefixes = ["video_embedder.", "final_linear_video.",
                         "layers.", "rope.", "time_embedding."]
    for pre in required_prefixes:
        if not any(k.startswith(pre) for k in all_keys):
            print(f"ERROR: no keys with prefix {pre}", file=sys.stderr)
            ok = False
    n_layers = len({k.split(".")[1] for k in all_keys
                    if k.startswith("layers.") and k.split(".")[1].isdigit()})
    print(f"  transformer keys={len(all_keys)} layers={n_layers} "
          f"text_embedder_keys={sum(k.startswith('text_embedder.') for k in all_keys)}")
    if n_layers != 42:
        print(f"ERROR: expected 42 layers, got {n_layers}", file=sys.stderr)
        ok = False

    vae_path = root / "vae/diffusion_pytorch_model.safetensors"
    with safe_open(str(vae_path), framework="pt") as f:
        meta = f.metadata() or {}
        vae_keys = set(f.keys())
    rm = [k for k in vae_keys if k.endswith("running_mean")]
    if not rm:
        print("ERROR: VAE running_mean not found", file=sys.stderr)
        ok = False
    else:
        with safe_open(str(vae_path), framework="pt") as f:
            for k in rm:
                t = f.get_tensor(k)
                print(f"  vae {k} shape={tuple(t.shape)}")
                if t.numel() != 128:
                    print(f"ERROR: BN stat dim != 128 for {k}", file=sys.stderr)
                    ok = False

    audit = {
        "repo_id": REPO_ID,
        "verified_files": REQUIRED_FILES,
        "transformer_keys": len(all_keys),
        "layers": n_layers,
        "text_embedder_keys_in_shards":
            sum(k.startswith("text_embedder.") for k in all_keys),
        "vae_keys": len(vae_keys),
        "sha256": {},
    }
    if sha256:
        for rel in REQUIRED_FILES:
            p = root / rel
            print(f"  sha256 {rel} ...", flush=True)
            audit["sha256"][rel] = _sha256_file(p)
    (root / "asset_audit.json").write_text(
        json.dumps(audit, indent=2), encoding="utf-8")
    print("verify", "PASS" if ok else "FAIL")
    return 0 if ok else 1


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("cmd", choices=["inspect", "download", "verify"])
    ap.add_argument("--root", required=True, type=Path)
    ap.add_argument("--sha256", action="store_true")
    args = ap.parse_args()
    if args.cmd == "inspect":
        return cmd_inspect(args.root)
    if args.cmd == "download":
        return cmd_download(args.root)
    return cmd_verify(args.root, sha256=args.sha256)


if __name__ == "__main__":
    sys.exit(main())
