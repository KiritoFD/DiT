"""Serial S4 inference with on-demand GPU placement for 110k."""

import base64
import io
from collections import deque
import json
import os
import unicodedata
import threading
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from pathlib import Path

import gradio as gr
import numpy as np
import opencc
import torch
from PIL import Image, ImageDraw, ImageFont
from tools.gradio_ui import app_s4 as ui
from tools.gradio_ui.references import build_index, reference_sheet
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
gpu = threading.Lock()
worker = ThreadPoolExecutor(max_workers=1)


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
def render_char(label, sid, writer, ch, steps, scale, seed, sampler, gamma):
    model, cfg = models[label]
    g = glyph(label, sid, ch).unsqueeze(0).cuda()
    gen = torch.Generator(device="cuda").manual_seed(seed)
    z = torch.randn(1, 4, 32, 32, device="cuda", generator=gen).contiguous(memory_format=torch.channels_last)
    kw = dict(
        g=g,
        y_script=torch.full((1,), ui.script_internal(sid), device="cuda"),
        y_callig=torch.full((1,), writer, device="cuda"),
        cfg_scale=scale,
    )
    flow = FlowMatching(num_steps=steps, sampler=sampler, sde_gamma=gamma)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        z = flow.ddim_sample_loop(model.forward_with_cfg, z.shape, x_T=z, model_kwargs=kw, device="cuda")
        rgb = vae.decode(z.float() / cfg.vae_scaling_factor + cfg.vae_shift_factor).sample.float()
    if not torch.isfinite(rgb).all():
        raise ValueError("非有限图像")
    return ((rgb.clamp(-1, 1) + 1) * 127.5)[0].permute(1, 2, 0).byte().cpu().numpy()


def sentence(text, script, writer, label, seed, steps, scale, sampler, gamma, convert):
    with gpu:
        yield from _frames(text, script, writer, label, seed, steps, scale, sampler, gamma, convert)


def _frames(text, script, writer, label, seed, steps, scale, sampler, gamma, convert):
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
    scripts = [ui.SCRIPT_NAMES[sid]] + [ui.SCRIPT_NAMES[s] for s in ui.SUPPORTED_SCRIPTS[writer] if s != sid]
    gallery, summary, entries = reference_sheet(
        references, ui.WRITER_NAMES[writer], scripts, todo, canvas, columns, NOTO
    )
    meta = dict(
        references=entries,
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
    model, _ = models[label]
    torch.cuda.reset_peak_memory_stats()
    try:
        if label == "110k":
            model.to("cuda")
        for done, (i, ch) in enumerate(todo, 1):
            tile = render_char(label, sid, writer, ch, int(steps), float(scale), int(seed) + i, sampler, float(gamma))
            rgba = ui._tile_to_rgba(tile)
            if not rgba[:, :, 3].any():
                raise gr.Error(f"第 {i + 1} 字「{ch}」输出为空，请更换种子")
            canvas.paste(Image.fromarray(rgba), (24 + i % columns * cell, 24 + i // columns * cell))
            status = f"{label} · {ui.WRITER_NAMES[writer]}{ui.SCRIPT_NAMES[sid]}书 · 已生成 {done}/{len(todo)} 字"
            if done < len(todo):
                yield np.asarray(canvas), status, None, gallery if done == 1 else gr.skip(), summary
    finally:
        if label == "110k":
            model.to("cpu")
        torch.cuda.empty_cache()
        print(
            f"{label} batch=1 peak_MiB={torch.cuda.max_memory_allocated() / 2**20:.0f} "
            f"idle_MiB={torch.cuda.memory_allocated() / 2**20:.0f} 110k={next(models['110k'][0].parameters()).device}",
            flush=True,
        )
    image = np.asarray(canvas)
    yield image, status, dict(image=image, meta=meta), gallery, summary


# Inline previews avoid a second image request through Quick Tunnel.
def start_preview(text, script, writer, label, seed, steps, scale, sampler, gamma, convert):
    frames = deque()

    def produce():
        for image, status, state, gallery, summary in sentence(
            text, script, writer, label, seed, steps, scale, sampler, gamma, convert
        ):
            if state is not None:
                frames.append((gr.update(value=image, visible=True), status, state, gallery, summary, ""))
                return
            alpha = Image.fromarray(image[:, :, 3])
            alpha.thumbnail((1080, 1080))
            buf = io.BytesIO()
            alpha.point(lambda v: 255 - v).save(buf, format="PNG")
            data = base64.b64encode(buf.getvalue()).decode("ascii")
            html = f'<img alt="逐字生成预览" style="display:block;width:100%;height:auto" src="data:image/png;base64,{data}">'
            frames.append((gr.skip(), status, None, gallery, summary, html))

    job = (frames, worker.submit(produce))
    return (
        job,
        gr.Timer(active=True),
        gr.update(interactive=False),
        gr.update(value=None, visible=False),
        "正在准备逐字生成…",
        None,
        None,
        "",
        "",
    )


def poll_preview(job):
    if not job:
        return (gr.skip(),) * 9
    frames, future = job
    if future.done() and future.exception():
        return (
            None,
            gr.Timer(active=False),
            gr.update(interactive=True),
            gr.update(value=None, visible=True),
            str(future.exception()),
            None,
            None,
            "",
            "",
        )
    if not frames:
        return (gr.skip(),) * 9
    frame = frames.popleft()
    if frame[2] is not None:
        return None, gr.Timer(active=False), gr.update(interactive=True), *frame
    return gr.skip(), gr.skip(), gr.skip(), *frame


def choose(writer):
    opts = ui.script_choices(writer)
    raw = "3" if 3 in ui.SUPPORTED_SCRIPTS[writer] else opts[0][1]
    return gr.update(choices=opts, value=raw), gr.update(
        value="110k" if raw == "8" else "pred50k", interactive=raw != "8"
    )


def main():
    global clean, common, vae, references
    references = build_index()
    clean = StdSoftGlyphStore("assets/clean7/std_bbox64", preload=False)
    common = StdSoftGlyphStore(os.environ.get("S4_STD_ROOT", str(ui.GLYPH_ROOT)), preload=False)
    for face in [XING, *FACES]:
        coverage.cmap(face)
    for label, path in PATHS.items():
        marker = json.loads(path.with_suffix(".pt.done").read_text())
        assert marker["size"] == path.stat().st_size and marker["atomic"]
        device = "cuda" if label == "pred50k" else "cpu"
        model, cfg, ck = load(path, device, use_ema=True)
        assert ck["train_steps"] == marker["step"] == int(path.stem)
        assert not ck.get("decoder_ema") and not ck.get("decoder")
        del ck
        models[label] = (model.requires_grad_(False).to(memory_format=torch.channels_last), cfg)
        print("loaded", label, device, flush=True)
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
        live = gr.HTML(elem_id="live-preview")
        image = gr.Image(label="整句结果", type="numpy", image_mode="RGBA", format="png", elem_id="sentence-output")
        gr.Markdown("### 同书家真迹参考（GT）")
        reference_status = gr.Textbox(label="匹配情况", interactive=False)
        gallery = gr.Image(
            label="原扫描二值图 · 与生成结果逐格对应",
            type="numpy",
            image_mode="RGBA",
            format="png",
            elem_id="reference-output",
            interactive=False,
        )
        gr.Markdown("优先显示同书体同字，橙字标明其他书体或待复核样本。参考图可能来自训练集，不参与生成。")
        state = gr.State()
        with gr.Accordion("评价与保存", open=False):
            scores = [
                gr.Radio(["未评分", *map(str, range(1, 11))], value="未评分", label=k)
                for k in ("整体", "字正确性", "书法家风格")
            ]
            save = gr.Button("保存本次")
        writer.change(choose, writer, [script, label], queue=False, api_name="choose")
        inputs = [text, script, writer, label, seed, steps, cfg, sampler, gamma, convert]
        outputs = [image, status, state, gallery, reference_status]
        job = gr.State()
        timer = gr.Timer(value=0.35, active=False)
        preview = [job, timer, button, *outputs, live]
        button.click(start_preview, inputs, preview, queue=False, show_progress="hidden", api_name=False)
        timer.tick(poll_preview, job, preview, queue=False, show_progress="hidden", api_name=False, trigger_mode="once")
        gr.Button(visible=False).click(sentence, inputs, outputs, api_name="render", concurrency_limit=1)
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
