"""EMA validation at each 5k milestone, in short-lived inference processes."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time


def evaluate(args):
    import torch
    from .data import Data
    from .engine import validate
    from src.moss_calli.model import NoTextMOSS
    torch.set_num_threads(4)
    state = torch.load(args.checkpoint, map_location='cpu', weights_only=False, mmap=True)
    model = NoTextMOSS(dim=896, ffn_dim=2432, num_heads=7, num_layers=30,
                      num_writers=8, num_scripts=3, style_sites=(9, 19, 29))
    model.load_state_dict(state['ema'], strict=True)
    model = model.cuda().eval().requires_grad_(False)
    data = Data(args.data)
    result = validate(model, data, 16)
    result.update(step=state['step'], state='EMA', microbatch=16,
        evaluator_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        source=str(args.checkpoint), config=state['config'])
    args.output.write_text(json.dumps(result, indent=2))
    print(json.dumps(result), flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--root', type=Path, required=True)
    p.add_argument('--data', type=Path, required=True)
    p.add_argument('--checkpoint', type=Path)
    p.add_argument('--output', type=Path)
    p.add_argument('--session', default='moss_C_s4_w1500')
    args = p.parse_args()
    if args.checkpoint:
        evaluate(args); return
    folder = args.root / 'evaluation_5k'
    folder.mkdir(exist_ok=True)
    for step in range(5000, 50001, 5000):
        output = folder / f'{step:07}.json'
        if output.exists():
            assert json.loads(output.read_text())['step'] == step
            continue
        checkpoint = args.root / f'{step:07}.pt'
        while not checkpoint.exists():
            running = subprocess.run(['tmux', 'has-session', '-t', args.session],
                                     stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            if running.returncode:
                raise RuntimeError(f'Training ended before checkpoint {step}')
            time.sleep(20)
        subprocess.run([sys.executable, '-m', 'tools.moss_calli.recovery.monitor',
                        '--root', str(args.root), '--data', str(args.data),
                        '--checkpoint', str(checkpoint), '--output', str(output)], check=True)


if __name__ == '__main__':
    main()
