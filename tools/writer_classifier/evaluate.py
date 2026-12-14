"""Evaluate frozen writer classification without inventing generated-domain acceptance."""
import argparse
import json
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from tools.writer_classifier.data import WriterDataset
from tools.writer_classifier.model import WriterClassifier


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--checkpoint', required=True, type=Path)
    parser.add_argument('--manifest-dir', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    ck = torch.load(args.checkpoint, map_location='cpu', weights_only=False)
    model = WriterClassifier().cuda().eval().requires_grad_(False)
    model.load_state_dict(ck['model'], strict=True)
    results = {}
    for panel in ('val_source', 'test_source'):
        dataset = WriterDataset(args.manifest_dir / f'{panel}.csv')
        correct = torch.zeros(8, device='cuda'); counts = torch.zeros_like(correct)
        with torch.inference_mode():
            for x, y, _ in DataLoader(dataset, batch_size=64, num_workers=4):
                y = y.cuda()
                with torch.autocast('cuda', dtype=torch.bfloat16):
                    pred = model(x.cuda()).argmax(1)
                counts += torch.bincount(y, minlength=8)
                correct += torch.bincount(y[pred == y], minlength=8)
        results[panel] = dict(n=len(dataset), per_writer=(correct / counts.clamp_min(1)).cpu().tolist(),
                              macro_accuracy=float((correct / counts).mean()))
    report = dict(accepted_for_generator=False, panels=results,
                  decision='pending_2afc_auc_vae_background_and_generated_domain_acceptance')
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2), encoding='utf-8')
    print(json.dumps(report), flush=True)


if __name__ == '__main__':
    main()
