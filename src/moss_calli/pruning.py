"""MOSS-Calli 结构化剪枝：张量切片与索引审计。

结构表（docs/Moss §4 / Distill §4，head_dim 恒 128）：

    阶段   Layers  Hidden  Heads  FFN
    A0     42      3072    24     8192   (~4.85B 无文本主干)
    P1     36      1536    12     4096   (~1.044B)
    P2     34      1280    10     3456   (~691M)
    P3     30       896     7     2432   (~301M)

切片规则（Distill §6.3）：
  * residual stream 全层共用同一 keep_hidden；
  * attention 按完整 128 维 head 删，q/k/v/o 同步；q/k_norm 只裁 head 行；
  * ffn_up_gate 的 hidden/gate 两半用同一 keep_ffn；ffn_down 同步；
  * shared_block_modulation / video_head_modulation 按 6/2 段分别裁 hidden；
  * 条件模块中依赖 hidden 的权重（glyph_content、script.proj、style_inj）
    用同一 keep_hidden；64ch 局部表征内部权重原样保留；
  * 层删除保留旧层号->新层号映射，style_sites 重定位。
"""
from __future__ import annotations

import torch

HEAD_DIM = 128

ARCH = {
    "A0": dict(layers=42, dim=3072, heads=24, ffn=8192),
    "P1": dict(layers=36, dim=1536, heads=12, ffn=4096),
    "P2": dict(layers=34, dim=1280, heads=10, ffn=3456),
    "P3": dict(layers=30, dim=896,  heads=7,  ffn=2432),
}

# 默认 style_sites（占层数比例 0.36/0.64/0.93，见 docs/Moss §5）
STYLE_FRACTIONS = (0.36, 0.64, 0.93)


def default_style_sites(num_layers: int) -> tuple:
    return tuple(sorted({min(num_layers - 1, int(round(f * num_layers)))
                         for f in STYLE_FRACTIONS}))


def remap_style_sites(old_sites, keep_layers):
    """旧层号 -> 新层号；被删层的 site 报错（调用方应保证锚点保留）。"""
    pos = {old: new for new, old in enumerate(keep_layers)}
    out = []
    for s in old_sites:
        if s not in pos:
            raise ValueError(f"style site layer {s} was pruned; anchors must be kept")
        out.append(pos[s])
    return tuple(sorted(set(out)))


def _head_rows(heads_keep: torch.Tensor, n_heads_src: int) -> torch.Tensor:
    """head 级行索引：每个保留 head 贡献 HEAD_DIM 行。"""
    return (heads_keep[:, None] * HEAD_DIM
            + torch.arange(HEAD_DIM)).flatten()


def _mod_rows(dim_keep: torch.Tensor, dim_src: int, n_chunks: int):
    """[n_chunks*dim_src, dim_src] -> 保留各 chunk 的 dim_keep 行。"""
    offs = torch.arange(n_chunks) * dim_src
    return (dim_keep[None, :] + offs[:, None]).flatten()


def slice_linear(w, row_idx=None, col_idx=None):
    """通用切片：Linear [out,in] / Conv [out,in,kh,kw] / 1-D。

    row_idx -> 输出通道维（2-D 的 -2，4-D 的 0）；
    col_idx -> 输入通道维（2-D 的 -1，4-D 的 1）。
    """
    if w.ndim == 1:
        assert col_idx is None
        return w[row_idx] if row_idx is not None else w
    rd = -2 if w.ndim == 2 else 0
    cd = -1 if w.ndim == 2 else 1
    if col_idx is not None:
        w = w.index_select(cd, col_idx)
    if row_idx is not None:
        w = w.index_select(rd, row_idx)
    return w


def slice_state_dict(sd: dict, *, keep_hidden, keep_heads, keep_ffn,
                     keep_layers, dim_src, ffn_src, heads_src) -> tuple:
    """对完整 state_dict（主干+条件）做结构化切片。

    返回 (new_sd, manifest)。manifest['per_tensor'][dst] 记录
    {src, kind, row_idx/col_idx 摘要, shape}。
    未识别的 key 直接报错——不允许静默丢弃或保留。
    """
    kh = torch.as_tensor(keep_hidden, dtype=torch.long)
    kf = torch.as_tensor(keep_ffn, dtype=torch.long)
    kheads = torch.as_tensor(keep_heads, dtype=torch.long)
    layer_pos = {old: new for new, old in enumerate(keep_layers)}
    new_sd, manifest = {}, {"per_tensor": {}, "layer_old_to_new": layer_pos}

    def put(dst, src_key, kind, tensor, idx_info):
        new_sd[dst] = tensor
        manifest["per_tensor"][dst] = {"src": src_key, "kind": kind, **idx_info}

    for key, w in sd.items():
        # ---- 条件模块 ----
        if key.startswith("style_rep.") or key.startswith("glyph."):
            # R2 LocalCNN / GlyphEncoder 内部权重不依赖 hidden/channels 语义，
            # glyph 金字塔通道固定 (64,128,192) 不参与 hidden 剪枝 -> 原样继承
            put(key, key, "FRESH_CONDITION_TRANSFER", w, {})
            continue
        if key.startswith("script.embed."):
            # Embedding 输出维 = hidden，列必须与 script.proj 输入一致
            t = slice_linear(w, col_idx=kh)
            put(key, key, "FRESH_CONDITION_PRUNE", t, {"col_idx": "keep_hidden"})
            continue
        if key.startswith("glyph_content."):
            # [dim_new, content_ch] -> 行裁 hidden
            t = slice_linear(w, row_idx=kh)
            put(key, key, "FRESH_CONDITION_PRUNE", t,
                {"row_idx": "keep_hidden"})
            continue
        if key.startswith("script.proj."):
            t = slice_linear(w, row_idx=kh, col_idx=kh)
            put(key, key, "FRESH_CONDITION_PRUNE", t,
                {"row_idx": "keep_hidden", "col_idx": "keep_hidden"})
            continue
        if key.startswith("style_inj."):
            # local.0: [64, C+S+64,1,1] in_ch = dim+std+64；前 dim 列裁 hidden
            # local.2: [2*dim,64,3,3] -> gamma/beta 两半各裁 hidden
            # gain buffer 原样
            parts = key.split(".")
            if parts[-1] in ("weight", "bias") and "local.0" in key:
                if parts[-1] == "weight":
                    std_ch = w.shape[1] - dim_src - 64
                    cols = torch.cat([kh,
                                      torch.arange(dim_src, dim_src + std_ch + 64)])
                    t = slice_linear(w, col_idx=cols)
                    put(key, key, "FRESH_CONDITION_PRUNE", t,
                        {"col_idx": "keep_hidden+std+style"})
                else:
                    put(key, key, "FRESH_CONDITION_TRANSFER", w, {})
            elif parts[-1] in ("weight", "bias") and "local.2" in key:
                rows = torch.cat([kh, kh + dim_src])
                t = slice_linear(w, row_idx=rows)
                put(key, key, "FRESH_CONDITION_PRUNE", t,
                    {"row_idx": "keep_hidden x2(gamma,beta)"})
            else:
                put(key, key, "FRESH_CONDITION_TRANSFER", w, {})
            continue

        # ---- 主干 ----
        if key == "rope.bands":
            put(key, key, "DERIVED_BUFFER", w, {})
            continue
        if not key.startswith("layers."):
            t, info = _slice_top(key, w, kh, kf, kheads, dim_src, ffn_src,
                                 heads_src)
            if t is None:
                raise RuntimeError(f"unclassified backbone key: {key}")
            put(key, key, "TRANSFER_PRUNE", t, info)
            continue

        # layers.<old>.<rest>
        rest = key.split(".", 2)
        old_i = int(rest[1])
        sub = rest[2]
        if old_i not in layer_pos:
            manifest["per_tensor"][f"__drop__{key}"] = {
                "src": key, "kind": "PRUNE_LAYER"}
            continue
        new_i = layer_pos[old_i]
        dst = f"layers.{new_i}.{sub}"
        t, info = _slice_block(sub, w, kh, kf, kheads, dim_src, ffn_src,
                               heads_src)
        put(dst, key, "TRANSFER_PRUNE", t, info)

    return new_sd, manifest


def _slice_top(key, w, kh, kf, kheads, dim, ffn, heads):
    """非 layers.* 的主干张量。"""
    n_heads = heads
    if key == "video_embedder.weight":
        return slice_linear(w, row_idx=kh), {"row_idx": "keep_hidden"}
    if key == "video_embedder.bias":
        return w[kh], {"row_idx": "keep_hidden"}
    if key.startswith("time_embedding."):
        # Sequential: 0=Linear(freq_dim->dim), 2=Linear(dim->dim)
        # .0 只裁输出行（freq 维 256 不变）；.2 行列都裁 hidden
        idx = key.split(".")[1]
        if key.endswith(".weight"):
            if idx == "0":
                return slice_linear(w, row_idx=kh), {"row_idx": "keep_hidden"}
            return slice_linear(w, row_idx=kh, col_idx=kh), \
                {"row_idx": "keep_hidden", "col_idx": "keep_hidden"}
        return slice_linear(w, row_idx=kh), {"row_idx": "keep_hidden"}
    if key == "shared_block_modulation.weight":
        rows = _mod_rows(kh, dim, 6)
        return slice_linear(w, row_idx=rows, col_idx=kh), \
            {"row_idx": "keep_hidden x6", "col_idx": "keep_hidden"}
    if key == "shared_block_modulation.bias":
        return w[_mod_rows(kh, dim, 6)], {"row_idx": "keep_hidden x6"}
    if key == "video_head_modulation.weight":
        rows = _mod_rows(kh, dim, 2)
        return slice_linear(w, row_idx=rows, col_idx=kh), \
            {"row_idx": "keep_hidden x2", "col_idx": "keep_hidden"}
    if key == "video_head_modulation.bias":
        return w[_mod_rows(kh, dim, 2)], {"row_idx": "keep_hidden x2"}
    if key == "final_norm_video.weight":
        return w[kh], {"row_idx": "keep_hidden"}
    if key == "final_linear_video.weight":
        return slice_linear(w, col_idx=kh), {"col_idx": "keep_hidden"}
    return None, {}


def _slice_block(sub, w, kh, kf, kheads, dim, ffn, heads):
    """layers.* 内部张量。sub 形如 'proj.q.weight' / 'norm1.weight' 等。"""
    if sub in ("norm1.weight", "norm2.weight"):
        return w[kh], {"row_idx": "keep_hidden"}
    if sub in ("q_norm.weight", "k_norm.weight"):
        # _RMSNorm(head_dim=128)：权重是 [128] 且逐 head 共享，head_dim 不变
        # -> 完全保留（docs/Moss §6.3：Q/K Norm 的 head 内 128 维保持不变）
        return w, {"row_idx": "keep_all(head_dim fixed)"}
    if sub in ("proj.q.weight", "proj.k.weight", "proj.v.weight"):
        # [heads*128, dim] -> 行按 head 裁（每 head 128 行）、列裁 hidden
        rows = _head_rows(kheads, heads)
        return slice_linear(w, row_idx=rows, col_idx=kh), \
            {"row_idx": "keep_heads", "col_idx": "keep_hidden"}
    if sub == "proj.o.weight":
        # [dim, heads*128] -> 行裁 hidden、列按 head 裁
        cols = _head_rows(kheads, heads)
        return slice_linear(w, row_idx=kh, col_idx=cols), \
            {"row_idx": "keep_hidden", "col_idx": "keep_heads"}
    if sub == "proj.ffn_up_gate.weight":
        # [2*ffn, dim]：前 ffn 行=hidden 支、后 ffn 行=gate 支，同一 keep_ffn
        ffn_src = w.shape[0] // 2
        rows = torch.cat([kf, kf + ffn_src])
        return slice_linear(w, row_idx=rows, col_idx=kh), \
            {"row_idx": "keep_ffn x2", "col_idx": "keep_hidden"}
    if sub == "proj.ffn_down.weight":
        # [dim, ffn] -> 行裁 hidden、列裁 ffn
        return slice_linear(w, row_idx=kh, col_idx=kf), \
            {"row_idx": "keep_hidden", "col_idx": "keep_ffn"}
    raise RuntimeError(f"unclassified block key: {sub}")
