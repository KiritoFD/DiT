"""MOSS 主干权重懒加载与白名单审计。

契约（docs/Moss §3.2）：
  text_embedder.*   -> DROP_TEXT，显式登记
  其余原始 key     -> TRANSFER，必须完整继承
  rope.bands       -> DERIVED_BUFFER（推导常量，不落盘加载）
  任何无法分类的 key -> ERROR，不静默放行

加载方式：按 index.json 的 weight_map 逐分片 safe_open，逐 key copy_ 进
已实例化模型，避免 CPU 上同时持有两份 4.85B 权重。
"""
from __future__ import annotations

import json
from pathlib import Path

import torch

BACKBONE_PREFIXES = (
    "video_embedder.", "rope.", "time_embedding.",
    "shared_block_modulation.", "layers.",
    "final_norm_video.", "final_linear_video.", "video_head_modulation.",
)
DROP_PREFIXES = ("text_embedder.",)
DERIVED_KEYS = {"rope.bands"}


def classify_key(key: str) -> str:
    if key in DERIVED_KEYS:
        return "DERIVED_BUFFER"
    if key.startswith(DROP_PREFIXES):
        return "DROP_TEXT"
    if key.startswith(BACKBONE_PREFIXES):
        return "TRANSFER"
    return "UNKNOWN"


def load_index(model_dir) -> dict:
    model_dir = Path(model_dir)
    return json.loads(
        (model_dir / "transformer/diffusion_pytorch_model.safetensors.index.json")
        .read_text())


def iter_shard_tensors(model_dir, index=None):
    """逐分片产出 (key, tensor)。只打开 weight_map 引用的分片。"""
    from safetensors import safe_open
    model_dir = Path(model_dir)
    index = index or load_index(model_dir)
    weight_map = index["weight_map"]
    for shard in sorted(set(weight_map.values())):
        with safe_open(str(model_dir / "transformer" / shard), framework="pt") as f:
            for key in sorted(k for k, s in weight_map.items() if s == shard):
                yield key, f.get_tensor(key)


def expected_backbone_keys(model) -> set:
    """模型中应由 MOSS 主干权重填充的 key 集合（state_dict 名）。"""
    sd = model.state_dict()
    return {k for k in sd if k.startswith(BACKBONE_PREFIXES)}


def load_backbone(model, model_dir, manifest_path=None) -> dict:
    """把 TRANSFER 张量逐 key 拷入 model；返回审计 manifest。

    逐张量 copy_，不在 CPU 上同时持有两份 4.85B 权重；模型保持实例化时的
    device/dtype（调用方先决定 bf16/fp32 与目标设备）。
    """
    model_dir = Path(model_dir)
    index = load_index(model_dir)
    weight_map = index["weight_map"]

    # 预检：所有源 key 必须可分类；所有 TRANSFER key 必须在模型里有对应槽位
    src_keys = set(weight_map.keys())
    unknown = sorted(k for k in src_keys if classify_key(k) == "UNKNOWN")
    if unknown:
        raise RuntimeError(f"unclassified source keys: {unknown[:10]} "
                           f"({len(unknown)} total)")
    model_keys = set(model.state_dict().keys())
    transfer_src = {k for k in src_keys if classify_key(k) == "TRANSFER"}
    missing_in_model = sorted(transfer_src - model_keys)
    if missing_in_model:
        raise RuntimeError(f"source TRANSFER keys absent in model: "
                           f"{missing_in_model[:10]} ({len(missing_in_model)})")

    expected = expected_backbone_keys(model)
    not_in_source = sorted(expected - transfer_src - DERIVED_KEYS)
    if not_in_source:
        raise RuntimeError(f"model backbone keys missing from source: "
                           f"{not_in_source[:10]} ({len(not_in_source)})")

    # rope.bands 是推导常量：核对数值一致但不 copy（_load_from_state_dict
    # 已保证重建；这里直接验证）。
    bands_model = model.rope.bands.detach().cpu()

    stats = {"TRANSFER": 0, "DROP_TEXT": 0, "DERIVED_BUFFER": 0,
             "numel": 0, "per_tensor": {}}
    sd = model.state_dict()
    with torch.no_grad():
        for key, tensor in iter_shard_tensors(model_dir, index):
            cls = classify_key(key)
            stats[cls] += 1
            if cls == "DERIVED_BUFFER":
                if key == "rope.bands" and not torch.equal(
                        tensor.detach().cpu().float(), bands_model.float()):
                    raise RuntimeError("rope.bands mismatch vs derived bands")
                continue
            if cls != "TRANSFER":
                continue
            stats["numel"] += tensor.numel()
            slot = sd[key]
            if slot.shape != tensor.shape:
                raise RuntimeError(f"shape mismatch {key}: "
                                   f"{tuple(slot.shape)} vs {tuple(tensor.shape)}")
            slot.copy_(tensor.to(slot.device, slot.dtype))
            stats["per_tensor"][key] = {
                "shape": list(tensor.shape), "dtype": str(tensor.dtype),
                "source": "MOSS-Image-Base",
            }

    dropped = sorted(k for k in src_keys if classify_key(k) == "DROP_TEXT")
    manifest = {
        "model_dir": str(model_dir),
        "index": str(model_dir / "transformer/diffusion_pytorch_model.safetensors.index.json"),
        "weight_map_shards": sorted(set(weight_map.values())),
        "source_keys": len(src_keys),
        "transfer_keys": stats["TRANSFER"],
        "transfer_numel": stats["numel"],
        "drop_text_keys": len(dropped),
        "drop_text_sample": dropped[:8],
        "derived_buffers": ["rope.bands"],
        "fresh_condition_keys": sorted(model_keys - expected - {"rope.bands"}),
        "per_tensor": stats["per_tensor"],
    }
    if manifest_path:
        Path(manifest_path).parent.mkdir(parents=True, exist_ok=True)
        Path(manifest_path).write_text(json.dumps(manifest, indent=2),
                                       encoding="utf-8")
    return manifest


def fresh_condition_keys(model) -> set:
    """模型中不属于 MOSS 主干、需新初始化的 key（glyph/style/script 等）。"""
    return {k for k in model.state_dict()
            if not k.startswith(BACKBONE_PREFIXES) and k != "rope.bands"}
