"""Seal specs and configs on 4090 for 10k-step Stage-1/2 supervision arms from 100k parent."""
import copy
import json
from pathlib import Path
import torch


def main():
    root = Path("/root/Workspace/DiT")
    base = root / "assets/flux-full"
    parent_run = base / "runs/S4_top8_flux_full_100k"
    parent = parent_run / "checkpoints/0100000.pt"
    eval_csv = str(root / "assets/remote96_eval_20261121/eval/eval_test200.csv")

    completion = json.loads((parent_run / "completion.json").read_text())
    parent_id = json.loads((parent_run / "identity.json").read_text())
    marker = json.loads(parent.with_suffix(".pt.done").read_text())
    assert completion["step"] == 100000 and completion["stopped"] is False
    assert completion["checkpoint_sha256"] == marker["sha256"]
    ckpt = torch.load(parent, map_location="cpu", weights_only=False)
    source = json.loads((base / "continue_100k.json").read_text())

    out_dir = base / "posttrain_1205"
    out_dir.mkdir(parents=True, exist_ok=True)
    stop = 110000
    horizon = 10000
    specs = [
        ("std_envelope", dict(arm_kind="std_envelope", std_alpha=1.5, std_sigma=2.5, pair_fraction=0.0, velocity_pair_weight=0.0)),
        ("std_envelope_pair", dict(arm_kind="std_envelope_pair", std_alpha=1.5, std_sigma=2.5, pair_fraction=0.25, velocity_pair_weight=1.0, velocity_pair_gradient_ratio=0.25)),
        ("mass_ortho_mid", dict(arm_kind="mass_ortho", ortho_t_min=0.25, ortho_t_max=0.65, ortho_weight=1.0, ortho_swd_weight=10.0, ortho_coh_weight=1.0, ortho_crisp_weight=0.1, ortho_max_norm_ratio=0.25, ortho_max_samples_per_step=32, ortho_microbatch=128, ortho_vae_chunk=8)),
    ]

    manifest = {}
    for arm, extra in specs:
        run = base / "runs" / f"S4_top8_flux_full_posttrain_1205_{arm}"
        run.mkdir(parents=True, exist_ok=True)
        spec = copy.deepcopy(source)
        spec.update(
            arm=arm,
            initialization="resume",
            source=str(parent),
            continues_identity=parent_id,
            schedule_restart=dict(origin=100000, horizon=horizon, warmup=300, peak_scale=0.5),
            sampler_epoch_steps=1000,
            sampler_epoch_origin=0,
            restart_base_lrs=ckpt["scheduler"]["base_lrs"],
            sampler_seed=int(source["config"]["seed"]),
            ema_decay=0.999,
            ema_interval=source["config"]["ema_interval"],
            ema_warmup=source["config"]["ema_warmup"],
        )
        spec["config"].update(
            output=str(run),
            max_steps=stop,
            lr_decay_steps=stop,
            pair_fraction=float(extra.get("pair_fraction", 0.0)),
            eval_csv=eval_csv,
            ckpt_every=1000,
            eval_every=1000,
        )
        spec["milestones"] = [103000, 106000, stop]
        spec["identity"] = dict(
            study="top8_flux_full_posttrain_4090_20261205",
            arm=arm,
            parent_identity=parent_id,
            resume_checkpoint=str(parent),
            resume_checkpoint_sha256=marker["sha256"],
            supervision=extra,
            schedule_restart=spec["schedule_restart"],
            contract=dict(start=100000, stop=stop, global_batch=spec["config"]["batch"], seed=spec["config"]["seed"]),
        )
        spec_path = out_dir / f"{arm}_spec.json"
        spec_path.write_text(json.dumps(spec, ensure_ascii=False, indent=2), encoding="utf-8")
        arm_cfg = dict(spec=str(spec_path), resume=str(parent), run=str(run), stop=stop, **extra)
        cfg_path = out_dir / f"{arm}_config.json"
        cfg_path.write_text(json.dumps(arm_cfg, ensure_ascii=False, indent=2), encoding="utf-8")
        manifest[arm] = dict(spec=str(spec_path), config=str(cfg_path), run=str(run))

    (out_dir / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(manifest, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
