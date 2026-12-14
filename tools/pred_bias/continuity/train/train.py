import argparse
import json
import sys
from functools import partial
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[4]))
from tools.pred_bias.continuity.train.config import Pilot
from tools.pred_bias.continuity.train.loss import StrokeBudget
from tools.posttrain_1203.supervision.train_arm import ArmConfig, run_std_envelope_arm
from tools.style_matrix import velocity_pair


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--resume", type=Path)
    args = parser.parse_args()
    options = json.loads(args.config.read_text())
    p = Pilot(**options)
    source = Path(p.parent)
    ck = source / "checkpoints" / f"{p.origin:07d}.pt"
    marker = json.loads(ck.with_suffix(".pt.done").read_text())
    assert marker["atomic"] and marker["step"] == p.origin and marker["size"] == ck.stat().st_size
    spec = json.loads((source / "resolved_arm_spec.json").read_text())
    cfg = spec["config"]
    assert cfg["compile"] and cfg["pair_fraction"] == 0.25 and cfg["data_csv"] == "assets/clean7/train.csv"
    end = p.origin + p.horizon
    cfg.update(output=p.output, microbatch=p.microbatch, max_steps=end, lr_decay_steps=end)
    name = "clean7_continuity"
    identity = dict(
        arm=name,
        study=name,
        config=cfg,
        pilot=options,
        pair_calibration_interval=1,
        resume_checkpoint_sha256=marker["sha256"],
    )
    spec.update(
        arm=name,
        continues_identity=spec["identity"],
        identity=identity,
        milestones=[p.origin + 100, p.origin + 500, end],
        schedule_restart=dict(origin=p.origin, horizon=p.horizon, warmup=100, peak_scale=0.1),
    )
    path = Path(p.output).parent / "spec.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        assert json.loads(path.read_text()) == spec
    else:
        path.write_text(json.dumps(spec, indent=2))
    velocity_pair.PairBudget = partial(StrokeBudget, pilot=p, cfg=cfg)
    run_std_envelope_arm(
        ArmConfig(
            "std_envelope_pair",
            str(path),
            str(args.resume or ck),
            p.output,
            end,
            std_alpha=0,
            pair_fraction=0.25,
            velocity_pair_weight=1.0,
            velocity_pair_gradient_ratio=0.25,
        )
    )


if __name__ == "__main__":
    main()
