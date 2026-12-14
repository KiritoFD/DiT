"""Seal matched S4-Control and S4-WC continuation specs from a parent checkpoint."""
import argparse
import hashlib
import json
from pathlib import Path

import torch


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--parent", required=True, type=Path)
    parser.add_argument("--classifier", type=Path)
    parser.add_argument("--acceptance", type=Path)
    parser.add_argument("--protocol", type=Path)
    parser.add_argument("--generated-audit", type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    marker = json.loads(args.parent.with_suffix(".pt.done").read_text())
    assert marker == {"sha256": marker["sha256"], "size": args.parent.stat().st_size,
                      "step": 110000, "step_source": "train_steps", "atomic": True}
    ck = torch.load(args.parent, map_location="cpu", weights_only=False, mmap=True)
    assert ck["train_steps"] == 110000 and ck["rng_meta"]["epoch_steps"] == 1000
    assert ck["rng_meta"]["ckpt_every"] == 1000 and len(ck["opt"]["param_groups"]) == 3
    assert "velocity_pair_calibration" in ck
    assert ck["velocity_pair_calibration"]["ratio"] == 0.25
    assert len(ck["delta"]) == len(ck["ema"])
    classifier = None
    if args.classifier:
        report = json.loads(args.acceptance.read_text())
        assert report["accepted_for_generator"], "Writer classifier admission failed"
        protocol = json.loads(args.protocol.read_text())
        assert protocol["writer_remap"] == {"颜真卿": 0, "王羲之": 1, "欧阳询": 2,
                                             "宋徽宗": 3, "苏轼": 4, "黄庭坚": 5,
                                             "怀素": 6, "米芾": 7}
        classifier_marker = json.loads(args.classifier.with_suffix(args.classifier.suffix + ".done").read_text())
        classifier = dict(classifier=str(args.classifier), classifier_sha256=classifier_marker["sha256"],
                          classifier_bytes=classifier_marker["size"],
                          acceptance_report=str(args.acceptance),
                          writer_script_mask=protocol["writer_script_mask"],
                          origin=110000, every=4, batch=8, microbatch=4, seed=90,
                          target_ratio=0.03, max_ratio=0.05, t_min=0.2, t_max=0.5)
        audit = json.loads(args.generated_audit.read_text())
        assert audit["agreement"] >= 0.75 and audit["n_pairs"] >= 200
    config = dict(ck["config"])
    config["microbatch"] = 128
    config["pair_fraction"] = 0.0
    parent_identity = ck.get("matrix_identity", ck.get("study_identity"))
    identity = dict(arm="S4-Control" if classifier is None else "S4-WC",
                    machine="3090", initialization="resume", source=str(args.parent),
                    resume_checkpoint_sha256=marker["sha256"], resume_checkpoint_bytes=marker["size"],
                    parent_identity=parent_identity, stop=140000,
                    sampler_epoch_steps=1000, sampler_epoch_origin=0,
                    pair_fraction=0.25, std_alpha=1.5, std_sigma=2.5,
                    velocity_pair_weight=1.0, velocity_pair_gradient_ratio=0.25,
                    seed=config["seed"], writer_style=classifier)
    spec = dict(identity=identity, continues_identity=parent_identity, source=str(args.parent),
                initialization="source", calibrate_gains=False, config=config,
                schedule_restart=dict(origin=110000, horizon=30000, warmup=500,
                                      peak_scale=1., min_lr_ratio=.1),
                restart_base_lrs=[1e-5] * 3, sampler_epoch_steps=1000,
                sampler_epoch_origin=0, sampler_seed=config["seed"],
                velocity_pair_weight=1.0, velocity_pair_gradient_ratio=.25,
                milestones=list(range(112500, 140001, 2500)))
    if classifier is not None:
        spec["writer_style"] = classifier
    args.out.mkdir(parents=True, exist_ok=True)
    payload = dict(spec=spec, identity_sha256=hashlib.sha256(
        json.dumps(identity, sort_keys=True, ensure_ascii=False).encode()).hexdigest(),
        parent_marker=marker, parent_step=ck["train_steps"], optimizer_groups=[
            {k: v for k, v in group.items() if k != "params"} for group in ck["opt"]["param_groups"]],
        pair_calibration=ck["velocity_pair_calibration"], checkpoint_hash_policy="marker only, no full parent rehash")
    out = args.out / ("control.json" if classifier is None else "s4_wc.json")
    out.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(out)


if __name__ == "__main__":
    main()
