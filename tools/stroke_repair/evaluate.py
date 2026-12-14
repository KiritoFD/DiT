"""Fixed 200-character, two-seed CFG1 Heun50 stroke-repair evaluation."""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import distance_transform_edt, label
from skimage.morphology import skeletonize
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src.unet.io import load
from src.utils.std_soft_glyph import StdSoftGlyphStore
from tools.stroke_repair.diagnose import decode, load_gray, load_vae, sample
from tools.stroke_repair.postprocess import _endpoint_data, _topology, _trace_spur, defect_regions, repair_mask
from tools.stroke_repair.repair_net import RepairNet, repair_image

ABSOLUTE_METRICS = ("endpoints", "branches", "fragments", "ink_mass", "width_p10", "width_p50",
                    "width_p90", "short_gap_pairs", "spur_proxy", "missing_skeleton_1px",
                    "extra_ink_ratio", "adhesion_bridge_ratio")
LIMITATIONS = [
    "短缺口配对只是端点几何代理，不能区分真实缺笔、装饰性端点或骨架提取误差。",
    "毛刺代理依赖短分支与局部宽度，不能可靠识别所有错误粘连或长毛刺。",
    "错误粘连代理测量预测墨迹对多个 GT 连通域的桥接，可能把正常交叉笔画误判为粘连。",
    "端点、分支、碎片和墨量必须结合逐样本图像审查，不能仅用碎片数或 Frag 比值替代缺笔断笔判断。",
    "所有指标在固定阈值二值图上计算，对灰度质量、抗锯齿和细笔画敏感。",
    "当前 clean7 字符均参与过父点训练，本面板不是未见字符测试；跨作品与未见字符需另建留出协议。",
]


def read_rows(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def select_rows(rows, count, target_slot):
    by_character = {}
    for row in sorted(rows, key=lambda r: int(r["img_id"])):
        by_character.setdefault(row["character"], row)
    preferred = [row for row in by_character.values() if row["slot_name"] == target_slot]
    other = [row for row in by_character.values() if row["slot_name"] != target_slot]
    preferred.sort(key=lambda r: r["character"])
    other.sort(key=lambda r: r["character"])
    selected = preferred[:count // 2] + other[:count - count // 2]
    if len(selected) != count:
        raise ValueError(f"Need {count} unique characters, found {len(selected)}")
    return selected


def image_metrics(gray, reference=None):
    ink = np.asarray(gray, dtype=np.float32) < 127.5
    skeleton = skeletonize(ink)
    endpoints, branches = _topology(skeleton)
    _, fragment_count = label(ink, structure=np.ones((3, 3)))
    distance = distance_transform_edt(ink)
    widths = 2 * distance[skeleton]
    width_values = np.percentile(widths, (10, 50, 90)) if len(widths) else np.zeros(3)
    endpoint_data, _ = _endpoint_data(skeleton, distance)
    short_gaps = 0
    for i, left in enumerate(endpoint_data):
        for right in endpoint_data[i + 1:]:
            gap = float(np.linalg.norm(np.array(left["point"]) - right["point"]))
            if 1 <= gap <= 4 and left["component"] != right["component"]:
                if np.dot(left["tangent"], right["tangent"]) < -0.35:
                    width_ratio = min(left["width"], right["width"]) / max(max(left["width"], right["width"]), 1e-6)
                    short_gaps += int(0.6 <= width_ratio <= 1.6)
    spurs = 0
    for start in zip(*np.nonzero(endpoints)):
        path, junction = _trace_spur(skeleton, start, branches, 6)
        if path is not None and junction and len(path) >= 2:
            path_widths = 2 * distance[np.array(path)[:, 0], np.array(path)[:, 1]]
            spurs += int(float(np.median(path_widths)) <= 3.0)
    result = dict(endpoints=int(endpoints.sum()), branches=int(branches.sum()),
                  fragments=int(fragment_count), ink_mass=float(ink.mean()),
                  width_p10=float(width_values[0]), width_p50=float(width_values[1]),
                  width_p90=float(width_values[2]), short_gap_pairs=int(short_gaps), spur_proxy=int(spurs),
                  missing_skeleton_1px=0.0, extra_ink_ratio=0.0, adhesion_bridge_ratio=0.0)
    if reference is None:
        return result
    ref = np.asarray(reference, dtype=np.float32) < 127.5
    ref_skeleton = skeletonize(ref)
    pred_distance = distance_transform_edt(~skeleton)
    result["missing_skeleton_1px"] = float((ref_skeleton & (pred_distance > 1.0)).sum()
                                           / max(1, int(ref_skeleton.sum())))
    distance_to_ref_ink = distance_transform_edt(~ref)
    result["extra_ink_ratio"] = float((ink & (distance_to_ref_ink > 3)).sum() / max(1, int(ink.sum())))
    ref_labels, ref_count = label(ref, structure=np.ones((3, 3)))
    if ref_count > 1 and ink.any():
        touched = np.zeros_like(ink, dtype=np.uint8)
        for component in range(1, ref_count + 1):
            near = cv2.dilate((ref_labels == component).astype(np.uint8), np.ones((7, 7), np.uint8)) > 0
            touched += (near & ink).astype(np.uint8)
        result["adhesion_bridge_ratio"] = float(((touched >= 2) & ink).sum() / max(1, int(ink.sum())))
    return result


def save_comparison(gt, parent, candidate, rows, seeds, path):
    records = [(seed, index) for seed in seeds for index in range(len(rows))]
    stride = max(1, len(records) // 24)
    records = records[::stride][:24]
    thumb = 128
    sheet = Image.new("L", (thumb * 4, len(records) * (thumb + 20)), 255)
    draw = ImageDraw.Draw(sheet)
    for column, title in enumerate(("GT", "parent", "candidate")):
        draw.text((column * thumb + 4, 2), title, fill=0)
    for row_index, (seed, index) in enumerate(records):
        y = row_index * (thumb + 20) + 18
        draw.text((2, y + 2), f"s{seed} {rows[index]['character']}", fill=0)
        for column, images in enumerate((gt, parent, candidate), 1):
            tile = Image.fromarray(images[index]).resize((thumb, thumb), Image.Resampling.NEAREST)
            sheet.paste(tile, (column * thumb, y))
    sheet.save(path)


def write_csv(path, records):
    with Path(path).open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)


def load_config(path):
    cfg = json.loads(Path(path).read_text())
    for key in ("parent", "candidate", "data_csv", "std_soft_root", "vae_path", "output"):
        if key not in cfg:
            raise KeyError(f"Missing evaluation config field: {key}")
    cfg.setdefault("characters", 200)
    cfg.setdefault("target_slot", "宋徽宗_楷")
    cfg.setdefault("seeds", [11, 29])
    cfg.setdefault("cfg_scale", 1.0)
    cfg.setdefault("heun_steps", 50)
    cfg.setdefault("microbatch", 2)
    if cfg["characters"] != 200 or cfg["seeds"] != [11, 29]:
        raise ValueError("Evaluation contract requires 200 characters and seeds [11, 29]")
    if cfg["cfg_scale"] != 1.0 or cfg["heun_steps"] != 50:
        raise ValueError("Evaluation contract requires CFG1 and Heun50")
    return cfg


def generate(model, model_cfg, bank, rows, seeds, cfg):
    generator = torch.Generator(device="cuda").manual_seed(20261211)
    noise = torch.randn(len(rows) * len(seeds), 4, 32, 32, device="cuda", generator=generator).cpu().numpy()
    expanded = [row for _ in seeds for row in rows]
    return sample(model, model_cfg, bank, expanded, noise, 50, 1.0, cfg["microbatch"])


def apply_candidate(path, images, device):
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    if "model" not in checkpoint:
        raise ValueError("Candidate repair checkpoint has no model state")
    if checkpoint.get("version") == 2:
        from tools.stroke_repair.repair_net_v2 import RepairNetV2, repair_image_v2
        model = RepairNetV2(tuple(checkpoint["config"]["channels"])).to(device).eval().requires_grad_(False)
        model.load_state_dict(checkpoint["model"], strict=True)
        return np.stack([repair_image_v2(model, image, device, checkpoint["config"]["threshold"])
                         for image in images])
    model = RepairNet(tuple(checkpoint["config"]["channels"])).to(device).eval().requires_grad_(False)
    model.load_state_dict(checkpoint["model"], strict=True)
    output = []
    for gray in images:
        ink = 1.0 - gray.astype(np.float32) / 255.0
        defect = defect_regions(gray < 128).astype(np.float32)
        repaired = repair_image(model, ink, defect, device)
        output.append(np.clip((1.0 - repaired) * 255, 0, 255).round().astype(np.uint8))
    return np.stack(output)


@torch.inference_mode()
def evaluate(cfg):
    if not torch.cuda.is_available():
        raise RuntimeError("Full evaluation requires CUDA; use --smoke for CPU verification")
    output = Path(cfg["output"])
    output.mkdir(parents=True, exist_ok=True)
    rows = select_rows(read_rows(cfg["data_csv"]), 200, cfg["target_slot"])
    gt_single = load_gray(rows)
    gt_metrics = [image_metrics(image) for image in gt_single]
    seeds = cfg["seeds"]
    gt = np.concatenate([gt_single, gt_single], axis=0)
    write_csv(output / "selection.csv", [dict(seed=seed, index=index, img_id=row["img_id"],
                                               character=row["character"], image_path=row["image_path"])
                                         for seed in seeds for index, row in enumerate(rows)])
    parent, parent_cfg, parent_ckpt = load(cfg["parent"], "cuda", use_ema=True)
    parent.requires_grad_(False).to(memory_format=torch.channels_last)
    bank = StdSoftGlyphStore(cfg["std_soft_root"], preload=False)
    vae = load_vae(cfg["vae_path"])
    parent_latents = generate(parent, parent_cfg, bank, rows, seeds, cfg)
    parent_images = decode(vae, parent_latents, parent_cfg, cfg["microbatch"])
    candidate_ckpt = None if cfg["candidate"] == "cpu" else torch.load(cfg["candidate"], map_location="cpu", weights_only=False)
    if cfg["candidate"] == "cpu":
        repaired = []
        for gray in parent_images:
            binary = gray < 128
            evidence = np.clip((128.0 - gray.astype(np.float32)) / 128.0, 0, 1)
            mask, _ = repair_mask(binary, evidence=evidence)
            output = gray.copy()
            output[mask.astype(bool) & ~binary] = 0
            output[binary & ~mask.astype(bool)] = 255
            repaired.append(output)
        candidate_images = np.stack(repaired)
        candidate_kind = "cpu_repair"
    elif "ema" in candidate_ckpt:
        candidate, candidate_cfg, candidate_ckpt = load(cfg["candidate"], "cuda", use_ema=True)
        candidate.requires_grad_(False).to(memory_format=torch.channels_last)
        candidate_latents = generate(candidate, candidate_cfg, bank, rows, seeds, cfg)
        candidate_images = decode(vae, candidate_latents, candidate_cfg, cfg["microbatch"])
        candidate_kind = "latent_checkpoint"
        del candidate
    else:
        base_images = parent_images
        if cfg.get("base") and Path(cfg["base"]).resolve() != Path(cfg["parent"]).resolve():
            base, base_cfg, _ = load(cfg["base"], "cuda", use_ema=True)
            base.requires_grad_(False).to(memory_format=torch.channels_last)
            base_latents = generate(base, base_cfg, bank, rows, seeds, cfg)
            base_images = decode(vae, base_latents, base_cfg, cfg["microbatch"])
            del base
        candidate_images = apply_candidate(cfg["candidate"], base_images, "cuda")
        candidate_kind = "pixel_repair_checkpoint"
    del parent
    del vae, bank
    torch.cuda.empty_cache()
    records = []
    summaries = {}
    for method, images in (("parent", parent_images), ("candidate", candidate_images)):
        values = []
        for seed_index, seed in enumerate(seeds):
            for index, row in enumerate(rows):
                flat_index = seed_index * len(rows) + index
                absolute = image_metrics(images[flat_index], gt_single[index])
                delta = {key: absolute[key] - gt_metrics[index][key] for key in ABSOLUTE_METRICS}
                record = dict(method=method, seed=seed, index=index, img_id=row["img_id"],
                              character=row["character"], **absolute,
                              **{f"delta_{key}": value for key, value in delta.items()})
                records.append(record)
                values.append(record)
        summaries[method] = {
            "mean": {key: float(np.mean([r[key] for r in values])) for key in ABSOLUTE_METRICS},
            "mean_delta_from_gt": {key: float(np.mean([r[f"delta_{key}"] for r in values]))
                                   for key in ABSOLUTE_METRICS},
        }
    summaries["candidate_minus_parent"] = {
        key: summaries["candidate"]["mean"][key] - summaries["parent"]["mean"][key]
        for key in ABSOLUTE_METRICS}
    write_csv(output / "samples.csv", records)
    summary = dict(contract=dict(characters=200, seeds=seeds, cfg_scale=1.0, heun_steps=50,
                                  selection="100 target-slot plus 100 other unique characters, lowest img_id row",
                                  target_slot=cfg["target_slot"],
                                  parent=str(cfg["parent"]), candidate=str(cfg["candidate"]),
                                  candidate_kind=candidate_kind),
                   methods=summaries, metric_limitations=LIMITATIONS)
    (output / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False))
    save_comparison(gt, parent_images, candidate_images, rows, seeds, output / "comparison.png")
    np.savez_compressed(output / "images.npz", gt=gt, parent=parent_images, candidate=candidate_images)
    print(json.dumps(dict(status="ok", output=str(output), samples=len(records)), ensure_ascii=False))


def run_smoke():
    gt = np.full((96, 96), 255, np.uint8)
    cv2.line(gt, (18, 48), (78, 48), 0, 1, cv2.LINE_8)
    parent = gt.copy()
    parent[45:52, 47:48] = 255
    parent[45:52, 47:48] = 64
    parent_binary = np.where(parent < 10, 0, 255).astype(np.uint8)
    repaired, audit = repair_mask(parent_binary < 128, evidence=parent.astype(np.float32) / 255)
    candidate = np.where(repaired > 0, 0, 255).astype(np.uint8)
    result = image_metrics(candidate, gt)
    parent_metrics = image_metrics(parent_binary, gt)
    if result["short_gap_pairs"] >= parent_metrics["short_gap_pairs"] and result["endpoints"] >= parent_metrics["endpoints"]:
        raise RuntimeError("Synthetic endpoint/gap proxies did not improve")
    print(json.dumps(dict(status="ok", added_pixels=audit["added_pixels"], candidate=result)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    if args.smoke:
        run_smoke()
        return
    if args.config is None:
        parser.error("--config is required unless --smoke is used")
    evaluate(load_config(args.config))


if __name__ == "__main__":
    main()
