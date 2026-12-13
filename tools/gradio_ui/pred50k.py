"""Two resident S4 EMAs, with literal STD lookup and batched sentence rendering."""

import json
import os
import unicodedata
from functools import lru_cache
from pathlib import Path

import gradio as gr
import numpy as np
import opencc
import torch
from PIL import Image, ImageDraw, ImageFont
from tools.gradio_ui import app_s4 as ui
from src.unet.io import load
from src.eval.decoder import load_eval_vae
from src.loss.flow_matching import FlowMatching
from src.utils.std_soft_glyph import FontCoverage, FontFace, StdSoftGlyphStore, render_base_mask, soften_mask

PATHS = {
    "pred50k": Path("runs/clean7_pair/S4/checkpoints/0050000.pt"),
    "110k": Path("assets/flux-full/runs/S4_top8_flux_full_posttrain_1205_std_envelope_pair/checkpoints/0110000.pt"),
}
FONT = Path("assets/serving/pred_fonts")
NOTO = "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"
FACES = [
    FontFace(str(FONT / "simkai.ttf")),
    FontFace(NOTO, 2),
    FontFace(str(FONT / "han/usr/share/fonts/truetype/hanazono/HanaMinA.ttf")),
    FontFace(str(FONT / "han/usr/share/fonts/truetype/hanazono/HanaMinB.ttf")),
    FontFace(str(FONT / "usr/share/fonts/opentype/unifont/unifont.otf")),
]
XING = FontFace(str(FONT / "STXINGKA.TTF"))
coverage = FontCoverage()
traditional = opencc.OpenCC("s2t")
ui.FONT_REMAP_PATH = Path("assets/clean7/font_remap.json")
models = {}


@lru_cache(maxsize=4096)
def glyph(label, sid, ch):
    if label == "pred50k" and not clean.missing([(sid, ch)]):
        return clean.get(sid, ch, sigma=0.65)
    if not common.missing([(sid, ch)]):
        return common.get(sid, ch, sigma=0.65)
    face = coverage.choose([XING, *FACES] if sid == 3 else FACES, ch)
    if face is None:
        return None
    mask = render_base_mask(ch, face)
    return torch.from_numpy(np.array(soften_mask(mask, 0.65))).float().div_(255).unsqueeze(0)


@torch.inference_mode()
def batch(label, sid, writer, items, steps, scale, seed, sampler, gamma):
    model, cfg = models[label]
    n = len(items)
    g = torch.stack([glyph(label, sid, ch) for i, ch in items]).cuda()
    z = torch.cat(
        [
            torch.randn(1, 4, 32, 32, device="cuda", generator=torch.Generator(device="cuda").manual_seed(seed + i))
            for i, ch in items
        ]
    ).contiguous(memory_format=torch.channels_last)
    kw = dict(
        g=g,
        y_script=torch.full((n,), ui.script_internal(sid), device="cuda"),
        y_callig=torch.full((n,), writer, device="cuda"),
        cfg_scale=scale,
    )
    flow = FlowMatching(num_steps=steps, sampler=sampler, sde_gamma=gamma)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        z = flow.ddim_sample_loop(model.forward_with_cfg, z.shape, x_T=z, model_kwargs=kw, device="cuda")
        rgb = vae.decode(z.float() / cfg.vae_scaling_factor + cfg.vae_shift_factor).sample.float()
    if not torch.isfinite(rgb).all():
        raise ValueError("非有限图像")
    return ((rgb.clamp(-1, 1) + 1) * 127.5).permute(0, 2, 3, 1).byte().cpu().numpy()


def sentence(text, script, writer, label, seed, steps, scale, sampler, gamma, convert):
    sid, writer = int(script), int(writer)
    if sid not in ui.SUPPORTED_SCRIPTS[writer]:
        raise gr.Error("请重新选择书家支持的书体")
    label = "110k" if sid == 8 else label
    raw = text.strip()
    text = traditional.convert(raw) if convert else raw
    if not 1 <= len(text) <= 256:
        raise gr.Error("每幅支持 1 至 256 字符，超长请分幅")
    todo = [(i, c) for i, c in enumerate(text) if not c.isspace() and not unicodedata.category(c).startswith("P")]
    if not todo:
        raise gr.Error("请至少输入一个汉字")
    missing = [f"{i + 1}「{c}」" for i, c in todo if glyph(label, sid, c) is None]
    if missing:
        raise gr.Error("缺少以下位置的字形，请替换后重试：" + "、".join(missing))
    columns = min(len(text), 8 if len(text) <= 64 else 16)
    cell = 266
    canvas = Image.new("RGBA", (38 + columns * cell, 38 + ((len(text) + columns - 1) // columns) * cell))
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.truetype(NOTO, 76, index=2)
    for i, c in enumerate(text):
        if unicodedata.category(c).startswith("P"):
            draw.text((152 + i % columns * cell, 152 + i // columns * cell), c, font=font, fill="#463f35", anchor="mm")
    meta = dict(
        ckpt=str(PATHS[label]),
        original_text=raw,
        text=text,
        char=text,
        auto_trad=convert,
        script_name=ui.SCRIPT_NAMES[sid],
        raw_script_id=sid,
        script_internal_id=ui.script_internal(sid),
        writer_id=writer,
        writer_name=ui.WRITER_NAMES[writer],
        seed=seed,
        steps=steps,
        cfg=scale,
        sampler=sampler,
        sde_gamma=gamma,
        glyph_count=len(todo),
        skipped_chars=[],
    )
    for start in range(0, len(todo), 16):
        part = todo[start : start + 16]
        pixels = batch(label, sid, writer, part, int(steps), float(scale), int(seed), sampler, float(gamma))
        for (i, ch), tile in zip(part, pixels, strict=True):
            rgba = ui._tile_to_rgba(tile)
            if not rgba[:, :, 3].any():
                raise gr.Error(f"第 {i + 1} 字「{ch}」输出为空，请更换种子")
            canvas.paste(Image.fromarray(rgba), (24 + i % columns * cell, 24 + i // columns * cell))
        done = start + len(part)
        image = np.asarray(canvas)
        status = f"{label} · {ui.WRITER_NAMES[writer]}{ui.SCRIPT_NAMES[sid]}书 · 已生成 {done}/{len(todo)} 字"
        yield image, status, dict(image=image, meta=meta) if done == len(todo) else None


def choose(writer):
    opts = ui.script_choices(writer)
    raw = "3" if 3 in ui.SUPPORTED_SCRIPTS[writer] else opts[0][1]
    return gr.update(choices=opts, value=raw), gr.update(
        value="110k" if raw == "8" else "pred50k", interactive=raw != "8"
    )


def main():
    global clean, common, vae
    clean = StdSoftGlyphStore("assets/clean7/std_bbox64", preload=False)
    common = StdSoftGlyphStore(os.environ.get("S4_STD_ROOT", str(ui.GLYPH_ROOT)), preload=False)
    for face in [XING, *FACES]:
        coverage.cmap(face)
    for label, path in PATHS.items():
        marker = json.loads(path.with_suffix(".pt.done").read_text())
        assert marker["size"] == path.stat().st_size and marker["atomic"]
        model, cfg, ck = load(path, "cuda", use_ema=True)
        assert ck["train_steps"] == marker["step"] == int(path.stem)
        assert not ck.get("decoder_ema") and not ck.get("decoder")
        del ck
        models[label] = (model.requires_grad_(False).to(memory_format=torch.channels_last), cfg)
        print("loaded", label, flush=True)
    vae = (
        load_eval_vae("cuda", "pretrained_models/sd-vae-ft-ema")
        .eval()
        .requires_grad_(False)
        .to(memory_format=torch.channels_last)
    )
    with gr.Blocks(title="书法生成 · 句幅") as demo:
        gr.HTML('<div class="hero"><h1>书法句幅</h1><p>楷书和行书默认使用 pred50k，怀素草书自动使用 110k。</p></div>')
        with gr.Row():
            with gr.Column(scale=5, elem_classes="paper-panel"):
                writer = gr.Radio(ui.writer_choices(8), value=3, label="书法家", elem_id="writer-radio")
                script = gr.Radio(ui.script_choices(3), value="0", label="支持的书体", elem_id="script-radio")
                text = gr.Textbox(
                    value="飞流直下三千尺。", label="一句话", lines=3, placeholder="最多 256 字符，支持标点"
                )
                convert = gr.Checkbox(value=True, label="自动转繁体")
            with gr.Column(scale=4, elem_classes="paper-panel"):
                label = gr.Radio(list(PATHS), value="pred50k", label="模型")
                with gr.Accordion("采样参数", open=False):
                    seed = gr.Number(value=0, precision=0, label="Seed")
                    steps = gr.Slider(2, 100, value=50, step=1, label="采样步数")
                    cfg = gr.Slider(0, 4, value=1, step=0.1, label="CFG")
                    sampler = gr.Radio(list(ui.SAMPLERS), value="heun", label="采样器")
                    gamma = gr.Slider(0, 1, value=0, step=0.05, label="SDE gamma")
        button = gr.Button("生成句幅", variant="primary", elem_id="generate-sentence")
        status = gr.Textbox(label="状态", interactive=False)
        image = gr.Image(label="整句结果", type="numpy", image_mode="RGBA", format="png", elem_id="sentence-output")
        state = gr.State()
        with gr.Accordion("评价与保存", open=False):
            scores = [
                gr.Radio(["未评分", *map(str, range(1, 11))], value="未评分", label=k)
                for k in ("整体", "字正确性", "书法家风格")
            ]
            save = gr.Button("保存本次")
        writer.change(choose, writer, [script, label], queue=False, api_name="choose")
        button.click(
            sentence,
            [text, script, writer, label, seed, steps, cfg, sampler, gamma, convert],
            [image, status, state],
            api_name="render",
            concurrency_limit=1,
        )
        save.click(lambda st, a, b, c: ui.save_rlhf(st, a, b, c), [state, *scores], status, api_name=False)
    demo.launch(
        server_name="127.0.0.1",
        server_port=int(os.environ.get("GRADIO_SERVER_PORT", "7860")),
        theme=ui.build_theme(),
        css=ui.PAGE_CSS,
        head=ui.PAGE_HEAD,
        # Gradio reuses radio labels across writers. Only choose() should filter them.
        js="() => { document.documentElement.classList.remove('dark'); document.body.classList.remove('dark'); }",
    )


if __name__ == "__main__":
    main()
