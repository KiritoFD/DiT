"""Joint weight energy, independent per-layer indices, and audited direct slicing."""
import hashlib
import json
from pathlib import Path
import torch
from src.moss_calli.pruning import _slice_top, _slice_block


def tensor_sha(t):
    return hashlib.sha256(t.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes()).hexdigest()


def file_sha(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(8 * 1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def normalize(x):
    x = x.float().cpu()
    return x / x.mean().clamp_min(1e-20)


@torch.no_grad()
def weight_scores(model):
    dim, heads, ffn = model.dim, model.heads, model.ffn_dim
    residual = torch.zeros(dim)
    head_scores, neuron_scores, layer_scores = [], [], []
    # Each incident tensor contributes a normalized per-coordinate energy.
    for name, p in model.named_parameters():
        if name.startswith('layers.'):
            continue
        w = p.float()
        if name.startswith('video_embedder') or name.startswith('time_embedding'):
            if w.shape[0] == dim:
                residual += normalize(w.square().reshape(dim, -1).mean(1))
            if w.ndim == 2 and w.shape[1] == dim:
                residual += normalize(w.square().mean(0))
        elif 'modulation' in name:
            residual += normalize(w.square().reshape(-1, dim, *w.shape[1:]).mean((0, *range(2, w.ndim + 1))))
            if w.ndim == 2:
                residual += normalize(w.square().mean(0))
        elif name == 'final_norm_video.weight':
            residual += normalize(w.square())
        elif name == 'final_linear_video.weight':
            residual += normalize(w.square().mean(0))
    for layer in model.layers:
        h = torch.zeros(heads)
        j = torch.zeros(ffn)
        energies = []
        for name in ('q', 'k', 'v'):
            w = layer.proj[name].weight.float()
            row = w.square().mean(1)
            h += normalize(row.reshape(heads, -1).mean(1))
            residual += normalize(w.square().mean(0))
            energies.append(w.square().mean().cpu())
        w = layer.proj['o'].weight.float()
        h += normalize(w.square().mean(0).reshape(heads, -1).mean(1))
        residual += normalize(w.square().mean(1))
        up, gate = layer.proj['ffn_up_gate'].weight.float().chunk(2, 0)
        down = layer.proj['ffn_down'].weight.float()
        j += normalize(up.square().mean(1)) + normalize(gate.square().mean(1))
        j += normalize(down.square().mean(0))
        residual += normalize(up.square().mean(0)) + normalize(gate.square().mean(0))
        residual += normalize(down.square().mean(1))
        residual += normalize(layer.norm1.weight.float().square())
        residual += normalize(layer.norm2.weight.float().square())
        energies.extend([w.square().mean().cpu(), up.square().mean().cpu(),
                         gate.square().mean().cpu(), down.square().mean().cpu()])
        head_scores.append(normalize(h))
        neuron_scores.append(normalize(j))
        layer_scores.append(torch.stack(energies).mean())
    return dict(L=normalize(torch.stack(layer_scores)), I=normalize(residual),
                H=torch.stack(head_scores), J=torch.stack(neuron_scores))


def choose(scores):
    # Shared local depth budget for A/B/C: five out of every seven blocks.
    layers = []
    for start in range(0, 42, 7):
        layers += (scores['L'][start:start + 7].topk(5).indices + start).tolist()
    return dict(L=sorted(layers), I=scores['I'].topk(896).indices.sort().values.tolist(),
                H=[x.topk(7).indices.sort().values.tolist() for x in scores['H']],
                J=[x.topk(2432).indices.sort().values.tolist() for x in scores['J']])


def binary(indices, device):
    masks = dict(L=torch.zeros(42, device=device), I=torch.zeros(3072, device=device),
                 H=torch.zeros(42, 24, device=device), J=torch.zeros(42, 8192, device=device))
    for k in ('L', 'I'):
        masks[k][indices[k]] = 1
    for k in ('H', 'J'):
        for i, ids in enumerate(indices[k]):
            masks[k][i, ids] = 1
    return masks


@torch.no_grad()
def sliced_state(model, indices):
    kh = torch.tensor(indices['I'])
    layer_pos = {old: new for new, old in enumerate(indices['L'])}
    result, audit = {}, {}
    for key, value in model.state_dict().items():
        w = value.cpu()
        if key == 'rope.bands':
            result[key] = w.clone()
            continue
        if key.startswith('layers.'):
            _, old, sub = key.split('.', 2)
            old = int(old)
            if old not in layer_pos:
                continue
            dst = f'layers.{layer_pos[old]}.{sub}'
            h, j = torch.tensor(indices['H'][old]), torch.tensor(indices['J'][old])
            tensor, info = _slice_block(sub, w, kh, j, h, 3072, 8192, 24)
        else:
            dst = key
            tensor, info = _slice_top(key, w, kh, None, None, 3072, 8192, 24)
            if tensor is None:
                raise ValueError(key)
        result[dst] = tensor.contiguous().clone()
        audit[dst] = dict(source_key=key, source_sha256=tensor_sha(w),
                          tensor_sha256=tensor_sha(result[dst]), shape=list(tensor.shape), **info)
    return result, audit


def save_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, ensure_ascii=False), encoding='utf-8')
