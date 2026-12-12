"""Single-seed S4 generator on the raw-scan binary export."""
import argparse
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[4]))
from tools.pred_bias.binary.train.config import load_config
from tools.pure_clean_v6 import train


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--resume", type=Path)
    args = parser.parse_args()
    config = load_config(args.config)
    run = Path(config.output)
    arm = "S4_clean7" if Path(config.data_csv).parent.name == "clean7" else "S4_raw_binary_v2"
    identity = dict(study=arm, arm=arm, config=asdict(config), sampling="csv_uniform_v1",
                    config_sha256=hashlib.sha256(args.config.read_bytes()).hexdigest(),
                    labels_sha256=hashlib.sha256((run.parent / "corrections.csv").read_bytes()).hexdigest(),
                    train_csv_size=Path(config.data_csv).stat().st_size,
                    contract=dict(global_batch=config.batch, seed=config.seed, max_steps=config.max_steps))
    spec = dict(arm=arm, kind="plain", initialization="scratch", source="", config=asdict(config),
                identity=identity, continues_identity=None, calibrate_gains=False,
                milestones=config.checkpoint_steps)
    path = run.parent / "spec.json"
    serialized = json.dumps(spec, indent=2)
    if path.exists():
        assert json.loads(path.read_text()) == json.loads(serialized)
    else:
        path.write_text(serialized)
    sys.argv = [sys.argv[0], "--spec", str(path), "--run", str(run), "--stop", str(config.max_steps)]
    if args.resume:
        sys.argv.extend(["--resume", str(args.resume)])
    train.main()


if __name__ == "__main__":
    main()
