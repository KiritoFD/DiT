"""Render the six paired sqrt-support pilot effects from the archived JSON."""
import json
from pathlib import Path

import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parent
RESULT = ROOT.parent / '1201' / 'support_sampling_pilot_results_20261202.json'
METRICS = [
    ('ssim', 'SSIM ↑ better'),
    ('lpips', 'LPIPS ↓ better'),
    ('ink_iou', 'Ink-IoU ↑ better'),
    ('skel_iou', 'Skeleton-IoU ↑ better'),
    ('frag_ratio', 'Component-count ratio ≈ 1'),
    ('soft_ink_ratio', 'Soft-ink ratio ≈ 1'),
]


def main():
    result = json.loads(RESULT.read_text(encoding='utf-8'))
    effects = result['paired_bootstrap']['sqrt_minus_control']
    fig, axes = plt.subplots(2, 3, figsize=(12, 6.4), constrained_layout=True)
    for ax, (key, title) in zip(axes.flat, METRICS):
        row = effects[key]
        delta = row['delta']
        low, high = row['ci95']
        color = '#2a9d8f' if ((key in ('ssim', 'ink_iou', 'skel_iou') and delta > 0) or
                              (key == 'lpips' and delta < 0)) else '#e76f51'
        ax.axvline(0, color='#444444', linestyle='--', linewidth=1)
        ax.errorbar(delta, 0, xerr=[[delta - low], [high - delta]], fmt='o',
                    color=color, ecolor=color, capsize=5, markersize=7, linewidth=2)
        ax.set_title(title, fontsize=11, weight='bold')
        ax.set_yticks([])
        ax.grid(axis='x', alpha=0.2)
        ax.spines[['top', 'right', 'left']].set_visible(False)
        ax.ticklabel_format(axis='x', style='sci', scilimits=(-2, 2))
        ax.text(.5, -.23, f'Δ {delta:+.5g}   95% CI [{low:+.5g}, {high:+.5g}]',
                transform=ax.transAxes, ha='center', va='top', fontsize=8)

    fig.suptitle('3090 support-sampling pilot: sqrt(n) − control\n'
                 'eval200 n=200; 192 character clusters; 5,000 paired bootstrap draws; all CIs cross zero',
                 fontsize=14, weight='bold')
    fig.savefig(ROOT / 'support_pilot_effects.png', dpi=180)


if __name__ == '__main__':
    main()
