"""LoRA r16 注入：仅 MOSS block 的 q/k/v/o/ffn_up_gate/ffn_down。

LoRALinear 继承 nn.Linear：weight/bias 参数名与原 state_dict 完全一致，
load_backbone 的逐 key copy_ 不受影响；新增 lora_A/lora_B 为 FRESH 参数。

精度约定：base 权重保持模型 dtype（bf16），LoRA A/B 为 FP32，
forward 中 LoRA 分支显式 .float() 计算后 cast 回输出 dtype。
初始化：A Kaiming uniform，B 全零 -> 初始 LoRA 路径严格为零。
"""
from __future__ import annotations

import math

import torch
from torch import nn
from torch.nn import functional as F

LORA_TARGETS = ("q", "k", "v", "o", "ffn_up_gate", "ffn_down")


class LoRALinear(nn.Linear):
    def __init__(self, base: nn.Linear, rank: int = 16, alpha: float = 16.0):
        super().__init__(base.in_features, base.out_features,
                         bias=base.bias is not None,
                         device=base.weight.device, dtype=base.weight.dtype)
        with torch.no_grad():
            self.weight.copy_(base.weight)
            if base.bias is not None:
                self.bias.copy_(base.bias)
        # LoRA 参数 FP32（小参数集，AdamW 原生精度）
        dev = base.weight.device
        self.lora_A = nn.Parameter(torch.empty(rank, base.in_features,
                                               dtype=torch.float32,
                                               device=dev))
        self.lora_B = nn.Parameter(torch.zeros(base.out_features, rank,
                                               dtype=torch.float32,
                                               device=dev))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
        self.scaling = float(alpha) / float(rank)
        self._base_frozen()

    def _base_frozen(self):
        self.weight.requires_grad_(False)
        if self.bias is not None:
            self.bias.requires_grad_(False)

    def forward(self, x):
        y = F.linear(x, self.weight, self.bias)
        lora = F.linear(F.linear(x.float(), self.lora_A), self.lora_B)
        return y + (lora * self.scaling).to(y.dtype)


def inject_lora(model, rank: int = 16, alpha: float = 16.0,
                targets=LORA_TARGETS) -> dict:
    """把 model.layers[i].proj[name] 的 Linear 替换为 LoRALinear。

    必须在 load_backbone 之前或之后均可（weight 会被 copy_ 覆盖；
    建议先 inject 再 load，让审计 manifest 看到最终结构）。
    返回 {"n_modules": int, "n_params": int}。
    """
    n_mod = n_par = 0
    for layer in model.layers:
        for name in targets:
            lin = layer.proj[name]
            assert isinstance(lin, nn.Linear) and not isinstance(lin, LoRALinear)
            layer.proj[name] = LoRALinear(lin, rank=rank, alpha=alpha)
            n_mod += 1
            n_par += layer.proj[name].lora_A.numel() + layer.proj[name].lora_B.numel()
    return {"n_modules": n_mod, "n_lora_params": n_par,
            "rank": rank, "alpha": alpha}


def merge_lora(model) -> None:
    """P0 结束：W += (B @ A) * scaling，替换回普通 nn.Linear。"""
    for layer in model.layers:
        for name in LORA_TARGETS:
            lin = layer.proj[name]
            if not isinstance(lin, LoRALinear):
                continue
            with torch.no_grad():
                delta = (lin.lora_B.float() @ lin.lora_A.float()) * lin.scaling
                w = lin.weight.detach().clone()
                w.add_(delta.to(w.dtype))
                b = lin.bias.detach().clone() if lin.bias is not None else None
            new = nn.Linear(lin.in_features, lin.out_features,
                            bias=b is not None, device=w.device, dtype=w.dtype)
            with torch.no_grad():
                new.weight.copy_(w)
                if b is not None:
                    new.bias.copy_(b)
            layer.proj[name] = new
