"""Run one S4-WC matched continuation through the official pair wrapper."""
import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tools.posttrain_1203.supervision.train_arm import ArmConfig, run_std_envelope_arm


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--spec", required=True, type=Path)
    parser.add_argument("--resume", required=True)
    parser.add_argument("--run", required=True)
    args = parser.parse_args()
    sealed = json.loads(args.spec.read_text(encoding="utf-8"))
    spec = sealed["spec"]
    assert spec["identity"]["stop"] == 140000
    assert spec["identity"]["source"] == args.resume
    runtime_spec = args.run / "resolved.json"
    runtime_spec.parent.mkdir(parents=True, exist_ok=True)
    runtime_spec.write_text(json.dumps(spec, ensure_ascii=False, indent=2), encoding="utf-8")
    run_std_envelope_arm(ArmConfig(arm_kind="std_envelope_pair", spec=str(runtime_spec),
                                   resume=args.resume, run=args.run, stop=140000,
                                   std_alpha=1.5, std_sigma=2.5, pair_fraction=.25,
                                   velocity_pair_weight=1., velocity_pair_gradient_ratio=.25))


if __name__ == "__main__":
    main()
