#!/usr/bin/env python3
"""T0 权重审计：不实例化 4.85B 参数（meta device），只核 key 分类与形状契约。

产出 assets/moss_calli/manifests/source_manifest_keys.json：
  - 源分片 key 全集分类计数（TRANSFER / DROP_TEXT / DERIVED_BUFFER / UNKNOWN）
  - 模型侧期望主干 key vs 源 TRANSFER key 的差集（必须为空）
  - FRESH 条件 key 清单
  - 每个 TRANSFER key 的 shape/dtype（来自 safetensors header，不读数据）
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.moss_calli.weight_loader import (classify_key, load_index,
                                          BACKBONE_PREFIXES, DERIVED_KEYS)


def _header_shapes(shard_path: Path) -> dict:
    """只读 safetensors header，返回 {key: (shape, dtype)}，不载数据。"""
    from safetensors import safe_open
    out = {}
    with safe_open(str(shard_path), framework="pt") as f:
        for k in f.keys():
            s = f.get_slice(k)
            out[k] = (list(s.get_shape()), str(s.get_dtype()))
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", required=True, type=Path)
    ap.add_argument("--num-writers", type=int, default=11)
    ap.add_argument("--num-scripts", type=int, default=13)
    ap.add_argument("--style-sites", default="15,27,39")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    index = load_index(args.model_dir)
    weight_map = index["weight_map"]

    # 源 key -> 分片
    src = {}
    for k, shard in weight_map.items():
        src[k] = shard

    counts = {"TRANSFER": 0, "DROP_TEXT": 0, "DERIVED_BUFFER": 0, "UNKNOWN": 0}
    unknown, dropped = [], []
    for k in src:
        c = classify_key(k)
        counts[c] += 1
        if c == "UNKNOWN":
            unknown.append(k)
        elif c == "DROP_TEXT":
            dropped.append(k)

    # meta-device 模型拿 key 集合（不分配显存/内存）
    sites = tuple(int(x) for x in args.style_sites.split(","))
    with torch.device("meta"):
        from src.moss_calli.model import NoTextMOSS
        model = NoTextMOSS(num_writers=args.num_writers,
                           num_scripts=args.num_scripts,
                           style_sites=sites)
    model_keys = set(model.state_dict().keys())
    backbone_expected = {k for k in model_keys
                         if k.startswith(BACKBONE_PREFIXES)}
    transfer_src = {k for k in src if classify_key(k) == "TRANSFER"}
    fresh = sorted(model_keys - backbone_expected - DERIVED_KEYS)

    report = {
        "model_dir": str(args.model_dir),
        "source_keys": len(src),
        "class_counts": counts,
        "unknown_keys": unknown,
        "drop_text_count": len(dropped),
        "drop_text_sample": sorted(dropped)[:16],
        "backbone_expected": len(backbone_expected),
        "transfer_src": len(transfer_src),
        "missing_in_model": sorted(backbone_expected - transfer_src - DERIVED_KEYS),
        "missing_in_source": sorted(transfer_src - backbone_expected),
        "fresh_condition_keys": fresh,
        "num_writers": args.num_writers,
        "num_scripts": args.num_scripts,
        "style_sites": list(sites),
    }
    ok = (not unknown and not report["missing_in_model"]
          and not report["missing_in_source"])
    report["status"] = "PASS" if ok else "FAIL"

    # shape 抽查：每类代表 key 的源 shape vs 模型 shape
    shape_check = {}
    problems = []
    sample_keys = [k for k in sorted(transfer_src)
                   if k.startswith(("video_embedder.", "time_embedding.0.",
                                    "shared_block_modulation.", "layers.0.",
                                    "layers.41.", "final_", "video_head_"))]
    shard_cache = {}
    for k in sample_keys:
        shard = src[k]
        if shard not in shard_cache:
            shard_cache[shard] = _header_shapes(args.model_dir / "transformer" / shard)
        sshape, sdtype = shard_cache[shard][k]
        mshape = list(model.state_dict()[k].shape) if k in model_keys else None
        shape_check[k] = {"src": sshape, "model": mshape, "dtype": sdtype}
        if mshape is not None and sshape != mshape:
            problems.append(k)
    report["shape_spot_check"] = shape_check
    report["shape_problems"] = problems
    if problems:
        ok = False
        report["status"] = "FAIL"

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({k: report[k] for k in
                      ("status", "source_keys", "class_counts",
                       "backbone_expected", "transfer_src", "missing_in_model",
                       "missing_in_source", "drop_text_count")}, indent=2))
    print(f"fresh_condition_keys={len(fresh)}")
    print(f"-> {args.out}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
