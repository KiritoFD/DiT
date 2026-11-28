"""Single-GT Qwen edit production; resumable, batch1, 800 candidates for review."""
import argparse, hashlib, json, time, traceback
from datetime import datetime, timezone
from pathlib import Path
import torch
from PIL import Image, ImageOps
from diffusers import QwenImageEditPlusPipeline
from prepare import prepare
from prompts import make_prompt, VERSION

MODEL = "/model/HuggingFace/ovedrive/Qwen-Image-Edit-2511-4bit"
SEEDS = (90,)
STRENGTHS = ("conservative", "aesthetic")

def save_json(path, value):
    path = Path(path)
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(path)

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--limit", type=int, default=400)
    args = p.parse_args()
    rows = prepare(args.out)
    torch.set_num_threads(4)
    torch.cuda.set_per_process_memory_fraction(.94)
    config = dict(model=MODEL, model_name="Qwen-Image-Edit-2511-4bit",
        requested_primary="FireRed-Image-Edit-1.0",
        fallback_reason="Local FireRed1.0 is mixed-FP8 ComfyUI single-file, without a loadable Diffusers pipeline",
        prompt_version=VERSION, seeds=list(SEEDS), strengths=list(STRENGTHS),
        steps=40, true_cfg_scale=4., guidance_scale=1., negative_prompt=" ",
        batch=1, resolution=1024, downsample=256, prompt_expansion=False,
        input="single original grayscale GT converted to RGB; no binarization",
        writer_in_prompt=False, std_in_prompt=False, target=400,
        scope="Top8 user approved", training_data_replacement=False)
    if (args.out / "config.json").exists():
        assert json.loads((args.out / "config.json").read_text()) == config
    save_json(args.out / "config.json", config)
    for folder in ("native1024", "train256", "metadata", "sources"):
        (args.out / folder).mkdir(exist_ok=True)
    jobs = [(row, strength, seed) for row in rows for strength in STRENGTHS for seed in SEEDS][:args.limit]
    pending = [(r, strength, seed) for r, strength, seed in jobs
               if not (args.out / "metadata" / f"{r['img_id']}_{strength}_{seed}.json").exists()]
    if not pending:
        print("NO_PENDING", flush=True); return
    print("LOAD_PIPELINE", MODEL, "pending", len(pending), flush=True)
    pipe = QwenImageEditPlusPipeline.from_pretrained(
        MODEL, torch_dtype=torch.bfloat16, local_files_only=True)
    pipe.to("cuda")
    pipe.vae.enable_tiling()
    pipe.set_progress_bar_config(disable=True)
    print("PIPELINE_READY", flush=True)
    completed = len(jobs) - len(pending)
    timings = []
    started = time.monotonic()
    for row, strength, seed in pending:
        stem = f"{row['img_id']}_{strength}_{seed}"
        source = Path(row["source_path"])
        assert hashlib.sha256(source.read_bytes()).hexdigest() == row["source_sha256"]
        with Image.open(source) as im:
            original = im.convert("RGB")
            input_image = ImageOps.pad(original, (1024, 1024),
                                      method=Image.Resampling.LANCZOS, color="white")
            original.save(args.out / "sources" / f"{row['img_id']}.png")
        prompt = make_prompt(row["character"], row["script"], strength)
        before = time.monotonic()
        with torch.inference_mode():
            output = pipe(image=[input_image], prompt=prompt,
                negative_prompt=" ", true_cfg_scale=4., guidance_scale=1.,
                num_inference_steps=40, height=1024, width=1024,
                num_images_per_prompt=1,
                generator=torch.Generator(device="cuda").manual_seed(seed)).images[0]
        assert output.size == (1024, 1024), output.size
        native = args.out / "native1024" / f"{stem}.png"
        small = args.out / "train256" / f"{stem}.png"
        output.save(native)
        output.resize((256, 256), Image.Resampling.LANCZOS).save(small)
        elapsed = time.monotonic() - before
        timings.append(elapsed); completed += 1
        metadata = dict(img_id=row["img_id"], source="gt", source_path=str(source),
            source_sha256=row["source_sha256"], character=row["character"],
            writer=row["calligrapher"], writer_id=row["calligrapher_id"],
            script=row["script"], script_id=row["script_id"], model=config["model_name"],
            model_path=MODEL, prompt_version=VERSION, prompt=prompt, strength=strength,
            seed=seed, status="candidate", review=None, native1024=str(native),
            train256=str(small), steps=40, true_cfg_scale=4., guidance_scale=1.,
            seconds=elapsed, quality_coverage_proxy=row["quality_coverage_proxy"],
            created_utc=datetime.now(timezone.utc).isoformat())
        save_json(args.out / "metadata" / f"{stem}.json", metadata)
        progress = dict(completed=completed, target=len(jobs), latest=stem,
            seconds_per_image=sum(timings[-8:]) / len(timings[-8:]),
            elapsed_seconds=time.monotonic()-started, status="running")
        progress["remaining_hours"] = (len(jobs)-completed)*progress["seconds_per_image"]/3600
        save_json(args.out / "progress.json", progress)
        print(json.dumps(progress), flush=True)
    save_json(args.out / "DONE.json", dict(completed=completed, target=len(jobs),
        status="candidates_ready_for_human_review", accepted=0))

if __name__ == "__main__":
    try:
        main()
    except Exception:
        traceback.print_exc()
        raise
