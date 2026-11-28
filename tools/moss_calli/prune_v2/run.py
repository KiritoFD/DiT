"""V2 P0/P1/P2 runner. P3 recovery selection is a separate, required stage."""
import argparse
import json
import shutil
import time
from pathlib import Path
import numpy as np
import torch
from .graph import ImageOnly, Gates, GlyphBridge
from .selection import (weight_scores, choose, binary, sliced_state, normalize,
                        file_sha, tensor_sha, save_json)
from .data import prepare, Data
from src.moss_calli.weight_loader import load_backbone


class ActivationStats:
    def __init__(self, model):
        self.model = model
        self.bin = 0
        self.count = [0, 0, 0]
        self.scores = [dict(L=torch.zeros(42), I=torch.zeros(3072),
                            H=torch.zeros(42, 24), J=torch.zeros(42, 8192)) for _ in range(3)]
        self.diagnostics = []
        self.top_statistics = [{name: torch.zeros(3072) for name in (
            'image_input', 'time', 'modulation', 'head_modulation', 'final_head_input')} for _ in range(3)]

    @torch.no_grad()
    def top(self, name, value):
        dims = tuple(range(value.ndim - 1))
        rms = value.float().square().mean(dims).sqrt().cpu()
        self.top_statistics[self.bin][name] += rms
        self.scores[self.bin]['I'] += normalize(rms)

    @torch.no_grad()
    def __call__(self, i, before, after, attention, activation, a, f, gate_a, gate_f):
        block = self.model.layers[i]
        s = self.scores[self.bin]
        delta = (after - before).float()
        s['L'][i] += delta.square().mean().sqrt().cpu()
        s['I'] += before.float().square().mean((0, 1)).sqrt().cpu()
        s['I'] += after.float().square().mean((0, 1)).sqrt().cpu()
        # Exact per-head projected and time-gated contribution RMS.
        h = attention.float().unflatten(-1, (24, 128))
        w = block.proj['o'].weight.float().reshape(3072, 24, 128)
        contributions = torch.einsum('bnhd,ohd->bnho', h, w)
        contributions *= gate_a[:, None, None].float()
        s['H'][i] += contributions.square().mean((0, 1, 3)).sqrt().cpu()
        # A single neuron's projected contribution is an outer product, so this
        # expression gives its exact RMS without materializing [B,N,J,3072].
        dw = block.proj['ffn_down'].weight.float()
        projection = torch.einsum('bo,oj->bj', gate_f.float().square(), dw.square()) / 3072
        contribution = (activation.float().square().mean(1) * projection).mean(0).sqrt()
        variability = activation.float().std((0, 1))
        s['J'][i] += normalize(contribution) + normalize(variability)
        if i == 0:
            self.count[self.bin] += 1
        self.diagnostics.append(dict(bin=self.bin, layer=i,
            input_rms=before.float().square().mean().sqrt().item(),
            output_rms=after.float().square().mean().sqrt().item(),
            displacement_rms=delta.square().mean().sqrt().item(),
            cosine=torch.nn.functional.cosine_similarity(before.float(), after.float(), dim=-1).mean().item(),
            attention_rms=a.float().square().mean().sqrt().item(),
            ffn_rms=f.float().square().mean().sqrt().item()))

    def combined(self, weights):
        return {k: normalize(weights[k]) + sum(normalize(s[k]) for s in self.scores) / 3
                for k in weights}


@torch.no_grad()
def export_candidate(name, model, indices, out, device):
    folder = out / name
    folder.mkdir(exist_ok=True)
    if (folder / 'indices.json').exists():
        assert json.loads((folder / 'indices.json').read_text()) == indices
    save_json(folder / 'indices.json', indices)
    sd, audit = sliced_state(model, indices)
    dense = ImageOnly(dim=896, ffn_dim=2432, heads=7, layers=30).to(dtype=torch.bfloat16)
    dense.load_state_dict(sd, strict=True)
    parameters = sum(p.numel() for p in dense.parameters())
    torch.save(dict(state_dict=sd, architecture=dict(dim=896, ffn_dim=2432, heads=7, layers=30),
                    stage='P2_image_only_unrecovered', condition_initialization='fresh_at_P3',
                    temporary_bridge_inherited=False), folder / 'dense.pt')
    save_json(folder / 'inheritance.json', dict(indices='indices.json', per_tensor=audit,
                                               parameters=parameters, strict_load=True))
    dense = dense.to(device).eval()
    masks = binary(indices, device)
    report = []
    # Paired numerical controls: same inputs, seeds, timesteps, RoPE and weights.
    for seed, t in [(17, .05), (29, .5), (43, .95)]:
        torch.manual_seed(seed)
        z = torch.randn(1, 128, 16, 16, device=device)
        times = torch.tensor([t], device=device)
        actual = model(z, times, masks)
        expected = dense(z, times)
        diff = (actual.float() - expected.float())
        item = dict(seed=seed, t=t, max_abs=diff.abs().max().item(),
                    rmse=diff.square().mean().sqrt().item(),
                    relative_l2=(diff.norm() / expected.float().norm().clamp_min(1e-12)).item())
        report.append(item)
        print(f'[equivalence {name}] {item}', flush=True)
    # BF16 shape-dependent GEMMs can amplify rounding. Strict FP32 check decides
    # graph correctness, rather than inventing a permissive BF16 threshold.
    dense = dense.float()
    model = model.float()
    torch.manual_seed(71)
    z = torch.randn(1, 128, 16, 16, device=device)
    controls = []
    with torch.backends.cuda.sdp_kernel(enable_flash=False, enable_math=True, enable_mem_efficient=False):
        for t in (.05, .5, .95):
            times = torch.tensor([t], device=device)
            actual, expected = model(z, times, masks), dense(z, times)
            diff = actual - expected
            control = dict(t=t, max_abs=diff.abs().max().item(),
                           rmse=diff.square().mean().sqrt().item(),
                           relative_l2=(diff.norm() / expected.norm().clamp_min(1e-12)).item())
            controls.append(control)
    fp32_passed = all(torch.isfinite(torch.tensor(c['max_abs'])) and c['max_abs'] < 3e-4 for c in controls)
    assert fp32_passed, 'Canonical hard-mask FP32 contraction must match physical slicing'
    assert all(r['max_abs'] == 0 for r in report), 'Canonical BF16 forward must match physical slicing exactly'
    # A full precision mathematical control separates indexing errors from
    # reduction-order rounding amplified by the frozen pruned network.
    dense.double(); model.double()
    double_masks = {k: v.double() for k, v in masks.items()}
    full_precision = []
    with torch.backends.cuda.sdp_kernel(enable_flash=False, enable_math=True, enable_mem_efficient=False):
        for t in (.05, .5, .95):
            times = torch.tensor([t], device=device, dtype=torch.float64)
            actual, expected = model(z.double(), times, double_masks), dense(z.double(), times)
            diff = actual - expected
            full_precision.append(dict(t=t, max_abs=diff.abs().max().item(),
                rmse=diff.square().mean().sqrt().item(),
                relative_l2=(diff.norm() / expected.norm().clamp_min(1e-12)).item()))
            torch.testing.assert_close(actual, expected, atol=1e-8, rtol=1e-8)
    save_json(folder / 'equivalence.json', dict(bf16=report, fp32_math=controls,
              fp32_max_abs_under_3e_minus4=bool(fp32_passed), fp64_math=full_precision, passed=True,
              decision='FP64 strict 1e-8 mathematical control; FP32/BF16 differences reported without suppression',
              covers=['RoPE', 'masked RMSNorm', 'time.0/.2', 'shared modulation',
                      'head gates', 'FFN gates', 'identity layers', 'final norm/head']))
    model.bfloat16()
    del dense, sd
    torch.cuda.empty_cache()
    print(f'[export] {name} {parameters:,} parameters', flush=True)


def learn(model, initial_scores, data, out, device, seed, microbatch):
    torch.manual_seed(seed)
    gates = Gates(initial_scores).to(device)
    bridge = GlyphBridge().to(device)
    opt = torch.optim.AdamW(list(gates.parameters()) + list(bridge.parameters()), lr=1e-3,
                            weight_decay=0.)
    start = 0
    resume = out / 'mask_resume.pt'
    if resume.exists():
        state = torch.load(resume, map_location=device, weights_only=False)
        gates.load_state_dict(state['gates']); bridge.load_state_dict(state['bridge'])
        opt.load_state_dict(state['optimizer']); start = state['step']
        torch.set_rng_state(state['cpu_rng'].cpu()); torch.cuda.set_rng_state_all([x.cpu() for x in state['cuda_rng']])
        data.rng.bit_generator.state = state['data_rng']
    save_json(out / 'trainable_parameters.json', dict(
        gates={n: p.numel() for n, p in gates.named_parameters()},
        gate_total=sum(p.numel() for p in gates.parameters()),
        bridge={n: p.numel() for n, p in bridge.named_parameters()},
        backbone_trainable=sum(p.numel() for p in model.parameters() if p.requires_grad),
        warmup_updates=128, mask_updates=512, effective_batch=8, microbatch=microbatch,
        gradient_estimator='canonical hard forward + full masked-graph output STE backward'))
    model.train()
    log = open(out / 'mask_training.jsonl', 'a', buffering=1)
    for step in range(start, 640):
        tick = time.monotonic()
        torch.cuda.reset_peak_memory_stats()
        opt.zero_grad(set_to_none=True)
        z0, glyph = data.batch(8)
        # Global batch sampled before accumulation. Each sample gets independent noise/time.
        noise = torch.randn_like(z0)
        times = torch.randn(8, device=device).sigmoid()
        zt = (1 - times[:, None, None, None]) * z0 + times[:, None, None, None] * noise
        loss_total = 0.
        progress = 0. if step < 128 else min(1., (step - 127) / 384)
        for j in range(0, 8, microbatch):
            end = min(8, j + microbatch)
            masks = gates(progress, train_masks=step >= 128)
            with torch.autocast('cuda', dtype=torch.bfloat16):
                content = bridge(glyph[j:end])
                pred = model(zt[j:end], times[j:end], masks, content, checkpointing=True)
            loss = (pred.float() - (noise[j:end] - z0[j:end])).square().flatten(1).mean(1).sum() / 8
            if not torch.isfinite(loss):
                raise RuntimeError(f'nonfinite loss at update {step + 1}')
            loss.backward()
            loss_total += loss.item()
        assert all(p.grad is None for p in model.parameters())
        gradients = {n: (0. if p.grad is None else p.grad.float().norm().item())
                     for n, p in gates.named_parameters()}
        gradients['bridge'] = sum(p.grad.float().square().sum().item()
                                  for p in bridge.parameters() if p.grad is not None) ** .5
        if step >= 128 and not all(v > 0 and np.isfinite(v) for v in gradients.values()):
            raise RuntimeError(f'invalid gradients {gradients}')
        torch.nn.utils.clip_grad_norm_(list(gates.parameters()) + list(bridge.parameters()), 1.)
        opt.step()
        item = dict(step=step + 1, phase='bridge_warmup' if step < 128 else 'mask',
                    loss=loss_total, seconds=time.monotonic() - tick, progress=progress,
                    allocated=torch.cuda.max_memory_allocated(), reserved=torch.cuda.max_memory_reserved(),
                    gradients=gradients, backbone_grads_none=True)
        log.write(json.dumps(item) + '\n')
        print(f'[mask] {item}', flush=True)
        if (step + 1) % 10 == 0 or step == 639:
            tmp = out / 'mask_resume.tmp'
            torch.save(dict(step=step + 1, gates=gates.state_dict(), bridge=bridge.state_dict(),
                            optimizer=opt.state_dict(), cpu_rng=torch.get_rng_state(),
                            cuda_rng=torch.cuda.get_rng_state_all(), data_rng=data.rng.bit_generator.state), tmp)
            tmp.replace(resume)
    log.close()
    model.eval()
    torch.save(gates.state_dict(), out / 'final_mask_logits.pt')
    return gates.indices()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--model-dir', type=Path, default=Path('pretrained_models/moss_image_base_minimal'))
    ap.add_argument('--csv', type=Path, default=Path('assets/new8_20261115/train.csv'))
    ap.add_argument('--glyph-dir', type=Path, default=Path('assets/new8_20261115/std_bbox64'))
    ap.add_argument('--seed', type=int, default=20261116)
    ap.add_argument('--calibration-samples', type=int, default=192)
    ap.add_argument('--microbatch', type=int, default=1)
    ap.add_argument('--a-only', action='store_true')
    args = ap.parse_args()
    assert args.microbatch in (1, 2, 4, 8)
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    device = 'cuda:0'
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.manual_seed(args.seed)
    sources = {str(p): file_sha(p) for p in sorted((args.model_dir / 'transformer').glob('*')) if p.is_file()}
    before_path = out / 'source_files_before.json'
    if before_path.exists():
        assert json.loads(before_path.read_text()) == sources, 'Source files changed since start'
    else:
        save_json(before_path, sources)
    code_paths = list(Path(__file__).parent.glob('*.py')) + [Path('src/moss_calli') / f
        for f in ('model.py', 'pruning.py', 'weight_loader.py', 'vae_contract.py')]
    save_json(out / 'code_manifest.json', {str(p): file_sha(p) for p in code_paths})
    for p in code_paths:
        dest = out / 'executed_code' / ('prune_v2' if p.parent.name == 'prune_v2' else 'moss_calli') / p.name
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(p, dest)
    model = ImageOnly().bfloat16().to(device)
    load_backbone(model, args.model_dir, out / 'source_load.json')
    model.requires_grad_(False).eval()
    scores = weight_scores(model)
    torch.save(scores, out / 'A_scores.pt')
    if not (out / 'A' / 'equivalence.json').exists():
        export_candidate('A', model, choose(scores), out, device)
    if args.a_only:
        return
    if not (out / 'data' / 'glyphs.npy').exists():
        (out / 'data').mkdir(exist_ok=True)
        prepare(out / 'data', args.csv, args.glyph_dir, args.model_dir, device, args.seed)
    data = Data(out / 'data', device, args.seed)
    if (out / 'B_scores.pt').exists():
        bscores = torch.load(out / 'B_scores.pt', weights_only=True)
    else:
        stats = ActivationStats(model)
        tick = time.monotonic()
        with torch.no_grad():
            for n, idx in enumerate(data.train[:args.calibration_samples]):
                stats.bin = n % 3
                t = (stats.bin + .5) / 3
                z, _ = data.batch(ids=[idx])
                noise = torch.randn_like(z)
                model(z * (1 - t) + noise * t, torch.tensor([t], device=device), observer=stats)
                if n % 12 == 0:
                    print(f'[calibrate] {n}/{args.calibration_samples} elapsed={time.monotonic()-tick:.1f}s', flush=True)
        bscores = stats.combined(scores)
        torch.save(dict(bins=stats.scores, count=stats.count, top=stats.top_statistics), out / 'activation_aggregates.pt')
        save_json(out / 'activation_diagnostics.json', stats.diagnostics)
        torch.save(bscores, out / 'B_scores.pt')
    if not (out / 'B' / 'equivalence.json').exists():
        export_candidate('B', model, choose(bscores), out, device)
    indices = learn(model, bscores, data, out, device, args.seed, args.microbatch)
    if not (out / 'C' / 'equivalence.json').exists():
        export_candidate('C', model, indices, out, device)
    after = {p: file_sha(p) for p in sources}
    assert sources == after, 'Source files changed!'
    save_json(out / 'source_files_after.json', after)
    save_json(out / 'P2_COMPLETE.json', dict(source_files_unchanged=True, candidates=['A', 'B', 'C'],
              next_required='P3 equal-budget 5k S4 recoverability and prune_valid evaluation; no winner selected'))


if __name__ == '__main__':
    main()
