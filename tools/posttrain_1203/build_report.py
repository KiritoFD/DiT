"""Render the completed 2026-12-03 paired pilot into a reviewable Markdown report."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
EVIDENCE = ROOT/'assets/posttrain_1203'
SCALAR = json.loads((EVIDENCE/'current_result_report.json').read_text(encoding='utf-8'))
SKELETON = json.loads((EVIDENCE/'analysis_results_full.json').read_text(encoding='utf-8'))['tolerant']


def metric_table(keys, labels, means, contrasts):
    lines = ['| Metric | Parent100k | Control103k | Treatment103k | Treatment − control, 95% character-cluster CI |',
             '|---|---:|---:|---:|---:|']
    for key, label in zip(keys, labels):
        source_key = 'frag' if key == 'frag_ratio' else key
        values = [means[arm][source_key] for arm in ('parent', 'control', 'treatment')]
        delta = contrasts['frag_ratio' if key == 'frag' else key]
        lines.append(f'| {label} | {values[0]:.4f} | {values[1]:.4f} | {values[2]:.4f} | '
                     f'{delta["delta"]:+.4f} [{delta["ci95"][0]:+.4f},{delta["ci95"][1]:+.4f}] |')
    return lines


def build():
    arms = {name: record['metrics'] for name, record in SCALAR['arms'].items()}
    lines = [
        '# 2026-12-03 · S4 foreground-alpha2 matched post-training report', '',
        '## Scope and protocol', '',
        'Single-seed, one-variable, 3090-only matched continuation from the full-state '
        '`flux-full@100k` checkpoint. Control used ordinary FM MSE; treatment changed only '
        'spatial weights to `normalize_mean(1 + 2 × target ink occupancy)`, pooled from '
        'the true target256 PNG to32×32. Target-dependent weighting changes the FM risk, '
        'so its FM loss is not an image-quality score. Both arms preserved optimizer/RNG/EMA, '
        'CSV-weighted sampling, seed90, batch512/micro256, compile, 1000-step sampler epochs '
        'and the same200-step half-peak LR restart.', '',
        'The assistant caused a temporary14:06 interruption by treating a status query as '
        'a stop request; the user had not asked to stop. The atomic102516 checkpoint was '
        'preserved. The user explicitly restored the goal at14:31; control resumed484 updates '
        'and completed103000. Treatment independently forked from the same100k parent and '
        'completed3000 updates.', '',
        '## Endpoints and evaluation protocol', '',
        '| Arm | Step | Protocol |', '|---|---:|---|']
    for arm in ('parent', 'control', 'treatment'):
        data = SCALAR['arms'][arm]
        protocol = data['protocol']
        lines.append(f'| {arm} | {data["step"]} | RTX3090, EMA, {protocol["sampler"]}{protocol["steps"]}, '
                     f'CFG{protocol["cfg"]}, batch{protocol["eval_batch"]}, shared fixed-noise CSV |')
    lines += [
        '', 'Both training arms reached103000 with `stopped=false` and atomic checkpoint '
        'publication. Parent/control/treatment evaluations completed serially on3090. They '
        'share the same200-row source CSV/order/noise, EMA, Heun50, CFG1 and batch16. The queue '
        'finished and the card returned to0%/15MiB. Character-cluster intervals describe this '
        'reused panel only; they do not include seed or source variance. This is not an '
        'independent test.', '', '## Scalar image metrics', '']
    lines += metric_table(
        ('ssim', 'lpips', 'ink_iou', 'skel_iou', 'frag_ratio', 'soft_ink_ratio', 'near_blank_rate'),
        ('SSIM ↑', 'LPIPS ↓', 'Ink-IoU ↑', 'Strict skeleton-IoU ↑',
         'Component ratio (≈1 reference)', 'Soft-ink ratio (≈1 reference)', 'Near-blank rate'),
        arms, SCALAR['treatment_minus_control'])
    lines += [
        '', 'Treatment Ink-IoU rises+0.04665 [0.03700,0.05638] and strict skeleton-IoU '
        '+0.00124 [0.00032,0.00215]. Meanwhile SSIM falls0.03979 [−0.04601,−0.03378], '
        'LPIPS worsens+0.01709 [0.01275,0.02141], and mean soft-ink ratio rises '
        '0.8982→1.3207 (+0.42245 [0.37112,0.47577]), about32% more ink than target. The '
        'predeclared scalar screen is **regressed**: LPIPS exceeds its+0.005 guard; ink '
        'absolute-error and component-ratio safeguards also fail. `accepted_model=false`.',
        '', '## Tolerance-aware skeleton structure', '']
    lines += metric_table(
        ('skeleton_f1_tol2', 'skeleton_f1_tol4', 'symmetric_chamfer_px'),
        ('Skeleton F1 tol2 ↑', 'Skeleton F1 tol4 ↑', 'Symmetric Chamfer px ↓'),
        SKELETON['overall'], SKELETON['treatment_minus_control'])
    lines += [
        '', 'A supplementary CPU pass used existing skeletonization on256px saved images, '
        'black-ink threshold0.5, Euclidean tolerance2px/4px, with no registration. Both-empty '
        'pairs score F1=1/Chamfer0; only-one-empty pairs F1=0 with diagonal Chamfer. No empty '
        'pairs occurred. Tolerance-aware structure improves on the panel: tol2 F1+0.00860 '
        '[0.00203,0.01530], tol4+0.01752 [0.00829,0.02691], Chamfer−1.224px '
        '[−1.710,−0.815]. This indicates extra skeleton overlap/recall while photometric '
        'fidelity and ink calibration worsen.', '', '## Support strata and slot coverage', '',
        'Eval200 has exact-cell zero80, low1–4:61, high5+:59. Of zero80,34 lie inside trained '
        'writer/script slots and46 in five untrained slots. Within34,20 characters appear '
        'elsewhere in training and14 are Unicode OOV; within46,41 appear elsewhere and5 are '
        'OOV. The trained 王羲之·行 slot has12,596 training rows but no eval samples.', '',
        '| Zero subgroup | n | ΔInk-IoU [95% CI] | ΔLPIPS [95% CI] | Δtol2 skeleton F1 [95% CI] |',
        '|---|---:|---:|---:|---:|']
    for group, skeleton_group, label in (
            ('zero_supported_slot', 'zero_trained_slot', 'Within trained slot'),
            ('zero_unsupported_slot', 'zero_untrained_slot', 'Untrained writer/script slot')):
        scalar = SCALAR['writer_script_slot_contrasts'][group]['treatment-control']
        skeleton = SKELETON['support_groups'][skeleton_group]['treatment_minus_control']['skeleton_f1_tol2']
        ink, lpips = scalar['ink_iou'], scalar['lpips']
        lines.append(f'| {label} | {ink["n"]} | {ink["delta"]:+.4f} '
                     f'[{ink["ci95"][0]:+.4f},{ink["ci95"][1]:+.4f}] | '
                     f'{lpips["delta"]:+.4f} [{lpips["ci95"][0]:+.4f},{lpips["ci95"][1]:+.4f}] | '
                     f'{skeleton["delta"]:+.4f} [{skeleton["ci95"][0]:+.4f},{skeleton["ci95"][1]:+.4f}] |')
    lines += ['', 'Both zero-support subgroups gain Ink-IoU/tolerance-F1 but also lose LPIPS '
              'and gain ink-mass error. This is not clean generalization evidence.', '',
              '## Hard cases', '',
              '| Character | Support | Arm | Ink-IoU | LPIPS ↓ | Strict skeleton-IoU | Soft ink | Component ratio |',
              '|---|---:|---|---:|---:|---:|---:|---:|']
    for hard in SCALAR['hard_cases']:
        for arm in ('parent', 'control', 'treatment'):
            data = hard['arms'][arm]
            lines.append(f'| {hard["character"]} img{hard["img_id"]} | {hard["support"]} | {arm} | '
                         f'{data["ink_iou"]:.4f} | {data["lpips"]:.4f} | {data["skel_iou"]:.5f} | '
                         f'{data["soft_ink_ratio"]:.3f} | {data["frag_ratio"]:.3f} |')
    v4_count = v5_count = 8
    lines += ['', '“乘”(support12) raw-GT metrics have a known white-on-black polarity mismatch; see the frozen polarity audit, not a near-blank interpretation. Raw scores for all arms (treatment IoU .0697, '
              'soft ink .208). “冠”(support46) treatment IoU .1616 is near control .1638, '
              'but soft ink rises .450→.529 and strict skeleton IoU falls .01169→.00937. '
              'Neither hard case is repaired.', '', '## Visual review', '', f'The real fixed20 GT/parent/control/treatment poster remains on3090 at `/root/Workspace/DiT/assets/flux-full/posttrain_1203/poster_foreground_103k.png`. Provenance records {v4_count}/20 V4 and {v5_count}/20 V5 historical images; missing rows including冠 are visibly marked 未存档. Eval200 covers8/9 training slots (王羲之·行 is absent) and is reused diagnostic evidence. The real poster is distinct from the prominently bannered synthetic layout test.', '', '## Decision', '',
              'This intervention trades photometric fidelity for more foreground overlap '
              'and tolerance-aware skeleton matches. The predeclared scalar screen is '
              '**regressed** (`accepted_model=false`); no style/author recognition gain '
              'was measured. Do not repeat alpha2 unchanged or stack another mechanism. '
              'Keep both sides of the tradeoff. Any next run should follow visual review '
              'and use a validated independent panel if available.', '', '## Reproducibility', '',
              '- Exact scalar comparison and endpoint identities: `assets/posttrain_1203/current_result_report.json` and `eval_snapshot_final.json`.',
              '- CPU tolerant-skeleton summary: `assets/posttrain_1203/analysis_results_full.json`; full JSON/CSV remain on3090.',
              '- Real20-character GT/history poster, row map and provenance remain on3090 under `assets/flux-full/posttrain_1203/`.',
              '- Training chronology and correction: `training.md`, `ckpts.md`, `1203.md`, `.agent_goal.md`.']
    return '\n'.join(lines) + '\n'


if __name__ == '__main__':
    path = ROOT/'docs/122/06_FOREGROUND_FM_RESULTS_20261203.md'
    path.write_text(build(), encoding='utf-8')
    print(path)
