"""Manifest all verified full-clean checkpoints for the final random-panel bakeoff."""
import hashlib
import json
from pathlib import Path

ROOT = Path("/root/Workspace/DiT")
BASE = ROOT / "assets/flux-full"
OUT = BASE / "final_random_eval_20261206"


def entry(name, checkpoint, vae=None, group="posttrain"):
    path = BASE / checkpoint
    marker_path = path.with_suffix(path.suffix + ".done")
    marker = json.loads(marker_path.read_text(encoding="utf-8"))
    if marker["atomic"] is not True or marker["size"] != path.stat().st_size:
        raise ValueError(f"Invalid checkpoint marker: {path}")
    return {
        "name": name,
        "group": group,
        "checkpoint": str(path),
        "marker": str(marker_path),
        "step": int(marker["step"]),
        "size": int(marker["size"]),
        "sha256": marker["sha256"],
        "vae": str(BASE / vae) if vae else None,
    }


def main():
    candidates = [
        entry("flux_full_50k", "runs/S4_top8_flux_full/checkpoints/0050000.pt", group="base"),
        entry("flux_full_100k", "runs/S4_top8_flux_full_100k/checkpoints/0100000.pt", group="base"),
        entry("std_envelope_103k", "runs/S4_top8_flux_full_posttrain_1205_std_envelope/checkpoints/0103000.pt"),
        entry("std_envelope_110k", "runs/S4_top8_flux_full_posttrain_1205_std_envelope/checkpoints/0110000.pt"),
        entry("pair_103k", "runs/S4_top8_flux_full_posttrain_1205_std_envelope_pair/checkpoints/0103000.pt"),
        entry("pair_110k", "runs/S4_top8_flux_full_posttrain_1205_std_envelope_pair/checkpoints/0110000.pt"),
        entry("freq_1125k", "runs/S4_top8_flux_full_posttrain_1206_freq_sharp_pair110/checkpoints/0112500.pt"),
        entry("freq_115k", "runs/S4_top8_flux_full_posttrain_1206_freq_sharp_pair110/checkpoints/0115000.pt"),
        entry("clean57_1125k", "runs/S4_top8_flux_full_posttrain_1205_clean57k_hz_cur/checkpoints/0112500.pt"),
        entry("clean57_115k", "runs/S4_top8_flux_full_posttrain_1205_clean57k_hz_cur/checkpoints/0115000.pt"),
        entry("patchgan_1125k", "runs/S4_top8_flux_full_posttrain_1206_patchgan_lpips_clean57k/checkpoints/0112500.pt"),
        entry("patchgan_115k", "runs/S4_top8_flux_full_posttrain_1206_patchgan_lpips_clean57k/checkpoints/0115000.pt"),
        entry("pixel_partial_1125k", "runs/S4_top8_flux_full_posttrain_1206_pixel_sharp_complete/checkpoints/0112500.pt", group="interrupted_partial"),
        entry("qwen_topology_1125k", "runs/S4_top8_flux_full_posttrain_1206_hz_qwen_topology_mix50/checkpoints/0112500.pt"),
        entry("qwen_topology_115k", "runs/S4_top8_flux_full_posttrain_1206_hz_qwen_topology_mix50/checkpoints/0115000.pt"),
        entry("qwen_area_matched_1125k", "runs/S4_top8_flux_full_posttrain_1206_hz_qwen_area_matched_mix50/checkpoints/0112500.pt"),
        entry("qwen_area_matched_115k", "runs/S4_top8_flux_full_posttrain_1206_hz_qwen_area_matched_mix50/checkpoints/0115000.pt"),
    ]
    vae9k = "posttrain_1205/decoder_polish_10k/vae_0009000"
    for name, checkpoint in [
        ("pair_110k_vae9k", "runs/S4_top8_flux_full_posttrain_1205_std_envelope_pair/checkpoints/0110000.pt"),
        ("flux_full_100k_vae9k", "runs/S4_top8_flux_full_100k/checkpoints/0100000.pt"),
        ("freq_115k_vae9k", "runs/S4_top8_flux_full_posttrain_1206_freq_sharp_pair110/checkpoints/0115000.pt"),
        ("patchgan_115k_vae9k", "runs/S4_top8_flux_full_posttrain_1206_patchgan_lpips_clean57k/checkpoints/0115000.pt"),
        ("qwen_topology_115k_vae9k", "runs/S4_top8_flux_full_posttrain_1206_hz_qwen_topology_mix50/checkpoints/0115000.pt"),
        ("qwen_area_matched_115k_vae9k", "runs/S4_top8_flux_full_posttrain_1206_hz_qwen_area_matched_mix50/checkpoints/0115000.pt"),
    ]:
        candidates.append(entry(name, checkpoint, vae=vae9k, group="decoder_cross_vae"))
    by_sha = {}
    for candidate in candidates:
        identity = (candidate["sha256"], candidate["vae"])
        if identity in by_sha:
            raise ValueError(f"Duplicate checkpoint/VAE identity: {candidate['name']} == {by_sha[identity]}")
        by_sha[identity] = candidate["name"]
    (OUT / "checkpoints_manifest.json").write_text(json.dumps({"n": len(candidates), "candidates": candidates}, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"n": len(candidates), "candidates": candidates}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
