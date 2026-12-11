"""Gradio front end for S4 calligraphy checkpoints and supported writer/script pairs."""
import argparse
import gc
import itertools
import json
import sys
import threading
import traceback
import unicodedata
from dataclasses import replace
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'tools/gradio_ui'))

import gradio as gr          # noqa: E402
import numpy as np           # noqa: E402
import torch                 # noqa: E402
from PIL import Image, ImageDraw, ImageFont  # noqa: E402

from check_assets import check_one   # noqa: E402

SAMPLERS = ('heun', 'euler')
DEFAULT_DEPLOY = dict(cfg=1.0, steps=50, sampler='heun', sde_gamma=0.0)
PAGE_CSS = """
:root, body, body.dark, .dark {
  color-scheme: light !important;
  background: #f4efe6 !important;
  color: #2c2621 !important;
}
.gradio-container {
  max-width: 1160px !important;
  margin: 0 auto !important;
  padding: 16px 20px 32px !important;
  font-family: 'Noto Sans CJK SC', 'PingFang SC', 'Microsoft YaHei', sans-serif !important;
  background: #f4efe6 !important;
  color: #2c2621 !important;
}
.gradio-container .block,
.gradio-container .form,
.gradio-container .panel,
.gradio-container .accordion,
.gradio-container fieldset {
  background: #fcf9f2 !important;
  color: #2c2621 !important;
  border-color: #e2d8c8 !important;
}
.gradio-container input:not([type="checkbox"]):not([type="radio"]):not([type="range"]),
.gradio-container textarea,
.gradio-container select {
  background: #fffdf8 !important;
  color: #2c2621 !important;
  border-color: #ddd2c0 !important;
}
.gradio-container input[type="checkbox"] {
  accent-color: #a64338 !important;
  cursor: pointer !important;
}
.gradio-container input[type="checkbox"]:checked {
  background-color: #a64338 !important;
  border-color: #a64338 !important;
}
.gradio-container input::placeholder,
.gradio-container textarea::placeholder {
  color: #9b8e80 !important;
}
.gradio-container label,
.gradio-container span[data-testid="block-info"],
.gradio-container .label-wrap,
.gradio-container .label-wrap span {
  color: #5c5046 !important;
  background: transparent !important;
}
.gradio-container fieldset .wrap label {
  background: #f2ebe0 !important;
  color: #3a322c !important;
  border: 1px solid #dfd4c3 !important;
  border-radius: 8px !important;
  transition: all 0.15s ease;
}
.gradio-container fieldset .wrap label:hover {
  background: #ebe1d2 !important;
  border-color: #cbbba4 !important;
}
.gradio-container fieldset .wrap label.selected {
  background: #f9ece9 !important;
  color: #8f2d22 !important;
  border-color: #a64338 !important;
  font-weight: 600 !important;
}
.hero {
  background: linear-gradient(135deg, #fffdf9 0%, #f9f3e8 100%);
  border: 1px solid #e2d8c8;
  border-left: 5px solid #a64338;
  border-radius: 14px;
  padding: 22px 28px;
  margin: 8px 0 18px;
  box-shadow: 0 2px 10px rgba(44, 38, 33, 0.04);
}
.hero h1 {
  margin: 0 0 6px;
  color: #2c2621;
  font-family: 'Noto Serif CJK SC', 'Songti SC', 'SimSun', serif;
  font-size: 30px;
  font-weight: 700;
  letter-spacing: .14em;
}
.hero p {
  margin: 0;
  color: #706458;
  font-size: 14px;
}
.paper-panel,
.result-panel {
  background: #fcf9f2 !important;
  border: 1px solid #e2d8c8 !important;
  border-radius: 14px !important;
  padding: 18px 20px !important;
  box-shadow: 0 2px 10px rgba(44, 38, 33, 0.04);
}
.result-panel {
  margin-top: 14px !important;
}
.paper-panel h3,
.result-panel h3,
.gradio-container .prose h3 {
  color: #2c2621 !important;
  margin-top: 0 !important;
  font-weight: 600 !important;
}
#sentence-output,
#sentence-output > div,
#sentence-output .image-container,
#sentence-output .image-frame,
#sentence-output .empty,
#sentence-output .wrap {
  background: #fffdf8 !important;
  color: #6b5f54 !important;
  border-color: #e2d8c8 !important;
}
#sentence-output {
  border-radius: 10px !important;
  overflow: hidden;
}
#sentence-output .generating,
#sentence-output .pending,
#sentence-output [data-testid="status-tracker"] {
  display: none !important;
}
#sentence-output img {
  opacity: 1 !important;
  filter: none !important;
}
#sentence-output .icon-button,
#sentence-output button {
  background: #f2ebe0 !important;
  color: #3a322c !important;
  border: 1px solid #dfd4c3 !important;
}
#generate-sentence {
  background: #a64338 !important;
  color: #ffffff !important;
  border-color: #a64338 !important;
  font-weight: 700 !important;
  font-size: 16px !important;
  letter-spacing: 0.08em;
  min-height: 46px !important;
  border-radius: 10px !important;
  margin: 10px 0 !important;
  box-shadow: 0 2px 8px rgba(166, 67, 56, 0.22);
}
#generate-sentence:hover {
  background: #8f362c !important;
  border-color: #8f362c !important;
}
footer, footer * {
  background: transparent !important;
  color: #8a7d70 !important;
}
"""

PAGE_HEAD = '<meta name="color-scheme" content="light">'

PAGE_JS = """
() => {
  const forceLight = () => {
    document.documentElement.classList.remove('dark');
    document.documentElement.style.colorScheme = 'light';
    if (document.body) {
      document.body.classList.remove('dark');
      document.body.style.colorScheme = 'light';
    }
  };
  forceLight();
  const obs = new MutationObserver(forceLight);
  obs.observe(document.documentElement, { attributes: true, attributeFilter: ['class'] });
  if (document.body) {
    obs.observe(document.body, { attributes: true, attributeFilter: ['class'] });
  }

  const SUPPORTED = {
    '0': ['0'], '1': ['0', '3'], '2': ['0'], '3': ['0'],
    '4': ['3'], '5': ['3'], '6': ['8'], '7': ['3'],
  };
  const WRITER_BY_NAME = {
    '颜真卿': '0', '王羲之': '1', '欧阳询': '2', '宋徽宗': '3',
    '苏轼': '4', '黄庭坚': '5', '怀素': '6', '米芾': '7',
  };
  const SCRIPT_BY_NAME = { '楷书': '0', '行书': '3', '草书': '8' };

  const syncScripts = () => {
    const wRoot = document.getElementById('writer-radio');
    const sRoot = document.getElementById('script-radio');
    if (!wRoot || !sRoot) return;
    const wChecked = wRoot.querySelector('input[type="radio"]:checked') ||
                     wRoot.querySelector('label.selected input[type="radio"]');
    let wid = wChecked ? String(wChecked.value) : '';
    if (!(wid in SUPPORTED)) {
      const wLabel = wRoot.querySelector('label.selected');
      const txt = wLabel ? wLabel.textContent.trim() : '';
      wid = WRITER_BY_NAME[txt] || '4';
    }
    const allowed = SUPPORTED[wid] || ['3'];
    const labels = Array.from(sRoot.querySelectorAll('.wrap label'));
    let firstAllowedInput = null;
    let curAllowed = false;
    for (const lbl of labels) {
      const inp = lbl.querySelector('input[type="radio"]');
      const sid = (inp && inp.value in SCRIPT_BY_NAME ? inp.value : null) ||
                  (inp && ['0', '3', '8'].includes(String(inp.value)) ? String(inp.value) : null) ||
                  SCRIPT_BY_NAME[lbl.textContent.trim()];
      const ok = allowed.includes(sid);
      lbl.style.display = ok ? '' : 'none';
      if (ok) {
        if (!firstAllowedInput) firstAllowedInput = inp;
        if (inp && inp.checked) curAllowed = true;
      }
    }
    if (!curAllowed && firstAllowedInput) {
      firstAllowedInput.click();
    }
  };

  document.addEventListener('change', (e) => {
    if (e.target && e.target.closest && e.target.closest('#writer-radio')) {
      setTimeout(syncScripts, 0);
    }
  });
  const initTimer = setInterval(() => {
    if (document.getElementById('writer-radio') && document.getElementById('script-radio')) {
      syncScripts();
      clearInterval(initTimer);
    }
  }, 50);

  let lastGenClick = 0;
  let genCooldownTimer = null;
  document.addEventListener('click', (e) => {
    const btn = e.target && e.target.closest ? e.target.closest('#generate-sentence') : null;
    if (!btn) return;
    const now = Date.now();
    if (now - lastGenClick < 5000) {
      e.preventDefault();
      e.stopImmediatePropagation();
      return;
    }
    lastGenClick = now;
    btn.style.opacity = '0.72';
    btn.style.cursor = 'not-allowed';
    if (genCooldownTimer) clearTimeout(genCooldownTimer);
    genCooldownTimer = setTimeout(() => {
      btn.style.opacity = '';
      btn.style.cursor = '';
    }, 5000);
  }, true);
}
"""


def build_theme():
    """Build a unified Xuan-paper light theme for both light and dark OS modes."""
    paper_bg = '#f4efe6'
    card_bg = '#fcf9f2'
    chip_bg = '#f2ebe0'
    chip_hover = '#ebe1d2'
    input_bg = '#fffdf8'
    ink = '#2c2621'
    ink_sub = '#6b5f54'
    border = '#e2d8c8'
    cinnabar = '#a64338'
    cinnabar_hover = '#8f362c'
    cinnabar_soft = '#f9ece9'
    cinnabar_ink = '#8f2d22'

    return gr.themes.Soft(
        primary_hue='red',
        neutral_hue='stone',
        radius_size='md',
    ).set(
        body_background_fill=paper_bg,
        body_background_fill_dark=paper_bg,
        body_text_color=ink,
        body_text_color_dark=ink,
        body_text_color_subdued=ink_sub,
        body_text_color_subdued_dark=ink_sub,
        background_fill_primary=card_bg,
        background_fill_primary_dark=card_bg,
        background_fill_secondary=chip_bg,
        background_fill_secondary_dark=chip_bg,
        block_background_fill=card_bg,
        block_background_fill_dark=card_bg,
        block_border_color=border,
        block_border_color_dark=border,
        block_label_background_fill=card_bg,
        block_label_background_fill_dark=card_bg,
        block_label_text_color=ink_sub,
        block_label_text_color_dark=ink_sub,
        block_title_background_fill=card_bg,
        block_title_background_fill_dark=card_bg,
        block_title_text_color=ink,
        block_title_text_color_dark=ink,
        block_info_text_color=ink_sub,
        block_info_text_color_dark=ink_sub,
        panel_background_fill=card_bg,
        panel_background_fill_dark=card_bg,
        panel_border_color=border,
        panel_border_color_dark=border,
        border_color_primary=border,
        border_color_primary_dark=border,
        border_color_accent=cinnabar,
        border_color_accent_dark=cinnabar,
        color_accent=cinnabar,
        color_accent_soft=cinnabar_soft,
        color_accent_soft_dark=cinnabar_soft,
        accordion_text_color=ink,
        accordion_text_color_dark=ink,
        input_background_fill=input_bg,
        input_background_fill_dark=input_bg,
        input_background_fill_focus=input_bg,
        input_background_fill_focus_dark=input_bg,
        input_background_fill_hover=input_bg,
        input_background_fill_hover_dark=input_bg,
        input_border_color=border,
        input_border_color_dark=border,
        input_border_color_focus=cinnabar,
        input_border_color_focus_dark=cinnabar,
        input_placeholder_color='#9b8e80',
        input_placeholder_color_dark='#9b8e80',
        checkbox_background_color=input_bg,
        checkbox_background_color_dark=input_bg,
        checkbox_background_color_selected=cinnabar,
        checkbox_background_color_selected_dark=cinnabar,
        checkbox_border_color=border,
        checkbox_border_color_dark=border,
        checkbox_border_color_selected=cinnabar,
        checkbox_border_color_selected_dark=cinnabar,
        checkbox_label_background_fill=chip_bg,
        checkbox_label_background_fill_dark=chip_bg,
        checkbox_label_background_fill_hover=chip_hover,
        checkbox_label_background_fill_hover_dark=chip_hover,
        checkbox_label_background_fill_selected=cinnabar_soft,
        checkbox_label_background_fill_selected_dark=cinnabar_soft,
        checkbox_label_border_color=border,
        checkbox_label_border_color_dark=border,
        checkbox_label_border_color_selected=cinnabar,
        checkbox_label_border_color_selected_dark=cinnabar,
        checkbox_label_text_color=ink,
        checkbox_label_text_color_dark=ink,
        checkbox_label_text_color_selected=cinnabar_ink,
        checkbox_label_text_color_selected_dark=cinnabar_ink,
        slider_color=cinnabar,
        slider_color_dark=cinnabar,
        loader_color=cinnabar,
        loader_color_dark=cinnabar,
        button_primary_background_fill=cinnabar,
        button_primary_background_fill_dark=cinnabar,
        button_primary_background_fill_hover=cinnabar_hover,
        button_primary_background_fill_hover_dark=cinnabar_hover,
        button_primary_border_color=cinnabar,
        button_primary_border_color_dark=cinnabar,
        button_primary_text_color='#ffffff',
        button_primary_text_color_dark='#ffffff',
        button_secondary_background_fill=chip_bg,
        button_secondary_background_fill_dark=chip_bg,
        button_secondary_background_fill_hover=chip_hover,
        button_secondary_background_fill_hover_dark=chip_hover,
        button_secondary_border_color=border,
        button_secondary_border_color_dark=border,
        button_secondary_text_color=ink,
        button_secondary_text_color_dark=ink,
    )

GLYPH_ROOT = ROOT / 'assets/serving/std_bbox64_8105_v1'
FONT_REMAP_PATH = ROOT / 'assets/new8_20261115/font_remap.json'
VAE9K = ROOT / 'assets/flux-full/posttrain_1205/decoder_polish_10k/vae_0009000'
RLHF_DIRNAME = 'rlhf'

WRITER_NAMES = {
    0: '颜真卿', 1: '王羲之', 2: '欧阳询', 3: '宋徽宗',
    4: '苏轼', 5: '黄庭坚', 6: '怀素', 7: '米芾',
}
SCRIPT_NAMES = {0: '楷', 3: '行', 8: '草'}
MODEL_NAMES = {
    'S4_top8_flux_full_100k': 'full100 · 基线',
    'S4_top8_flux_full_posttrain_1206_hz_qwen_area_matched_mix50': 'Qwen-area115k · 完整度',
    'S4_top8_flux_full_posttrain_1205_std_envelope_pair': 'pair110 · 默认',
}
SUPPORTED_SCRIPTS = {
    0: (0,), 1: (0, 3), 2: (0,), 3: (0,),
    4: (3,), 5: (3,), 6: (8,), 7: (3,),
}

_GLYPH_STORE = None
_FONT_REMAP = None
_OPENCC_S2T = None
_SAVE_SEQ = itertools.count(1)
_RUN_SEQ = itertools.count(1)
_RUNS = {}
_RUNS_LOCK = threading.Lock()
SCORE_KEYS = ('score_overall', 'score_char_correctness', 'score_style')


class _CompiledModel(torch.nn.Module):
    """Wrap a torch.compile(reduce-overhead) model so Heun v1+v2 never aliases CUDA Graph buffers."""

    def __init__(self, compiled):
        super().__init__()
        self.compiled = compiled

    def forward(self, *args, **kwargs):
        torch.compiler.cudagraph_mark_step_begin()
        out = self.compiled(*args, **kwargs)
        if isinstance(out, (tuple, list)):
            return tuple(x.clone() if torch.is_tensor(x) else x for x in out)
        return out.clone()


def _tile_to_rgba(tile, white_hi=240.0, ink_lo=170.0):
    """Convert a white-background RGB tile (H, W, 3) to clean anti-aliased RGBA."""
    rgb = tile.astype(np.float32)
    lum = 0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2]
    alpha = np.clip((white_hi - lum) / max(1.0, white_hi - ink_lo), 0.0, 1.0)
    # Un-premultiply against white so anti-aliased edges have no white halo.
    a3 = alpha[..., None]
    clean_rgb = np.where(a3 > 0.02, np.clip((rgb - (1.0 - a3) * 255.0) / np.maximum(a3, 0.02), 0.0, 255.0), 0.0)
    rgba = np.empty((tile.shape[0], tile.shape[1], 4), dtype=np.uint8)
    rgba[..., :3] = clean_rgb.astype(np.uint8)
    rgba[..., 3] = (alpha * 255.0).round().clip(0, 255).astype(np.uint8)
    return rgba


def _to_traditional(text):
    """Convert Simplified Chinese to Traditional Chinese using OpenCC (fallback zhconv)."""
    global _OPENCC_S2T
    if not text:
        return text
    if _OPENCC_S2T is None:
        try:
            import opencc
            _OPENCC_S2T = opencc.OpenCC('s2t')
        except Exception:                                     # noqa: BLE001
            _OPENCC_S2T = False
    if _OPENCC_S2T:
        return _OPENCC_S2T.convert(text)
    try:
        import zhconv
        return zhconv.convert(text, 'zh-hant')
    except Exception:                                         # noqa: BLE001
        return text


def glyph_store():
    """Module-level lazy singleton. Constructed on the first render, not at import time.

    preload=False is deliberate. The constructor then only validates index.csv + the
    PNGs; it never reads the font_path column or precomputes the training sigma grid.
    get() reads one PNG on demand and applies eval_sigma=0.65, returning ink≈1 float
    tensors. strict=True makes an unknown (script, char) a loud KeyError.
    """
    global _GLYPH_STORE
    if _GLYPH_STORE is None:
        if not (GLYPH_ROOT / 'index.csv').is_file():
            raise FileNotFoundError(
                f'字形库未找到：{GLYPH_ROOT / "index.csv"}')
        code = ROOT / 'src/utils/std_soft_glyph.py'
        if not code.is_file():
            raise FileNotFoundError(f'字形库读取器未打包：{code}')
        # Load this file stand-alone instead of `from src.utils.std_soft_glyph import ...`.
        # A normal package import would first execute src/utils/__init__.py, which eagerly
        # imports dataset / latent_dataset / samplers / glyph_latent / download -- all
        # deliberately EXCLUDED from this minimal inference bundle (training-only), so the
        # package import dies with ModuleNotFoundError. std_soft_glyph.py has NO relative
        # imports, so loading it by path is equivalent and keeps the pruned closure intact.
        import importlib.util
        spec = importlib.util.spec_from_file_location('_bundle_std_soft_glyph', code)
        mod = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = mod          # dataclasses needs the module registered
        try:
            spec.loader.exec_module(mod)
        except BaseException:
            sys.modules.pop(spec.name, None)
            raise
        _GLYPH_STORE = mod.StdSoftGlyphStore(
            str(GLYPH_ROOT), is_train=False, eval_sigma=0.65, preload=False, strict=True
        )
    return _GLYPH_STORE


def font_remap():
    """Raw script ids 0/3/8 -> model ids 0/1/2."""
    global _FONT_REMAP
    if _FONT_REMAP is None:
        _FONT_REMAP = json.loads(FONT_REMAP_PATH.read_text(encoding='utf-8'))
    return _FONT_REMAP


def script_internal(raw_script_id):
    """Map a raw script id to the model's script id."""
    return int(font_remap()[str(int(raw_script_id))])


def script_choices(writer_id):
    """Only the writer/script pairs present in the S4 training manifest."""
    remap = font_remap()
    return [(f'{SCRIPT_NAMES[int(k)]}书', str(k))
            for k in sorted(remap, key=int)
            if int(k) in SUPPORTED_SCRIPTS[int(writer_id)]]


def writer_choices(n_writers):
    """The eight S4 calligraphers with supported script pairs."""
    named = min(int(n_writers), len(WRITER_NAMES))
    return [(WRITER_NAMES[i], i) for i in range(named)]


def _writer_id(writer_label, n_writers):
    """Accept the '(null)' string (older callers) and the Radio's int value alike."""
    if writer_label in (None, '', '(null)', 'null', 'None', '无条件'):
        return n_writers
    try:
        return int(writer_label)
    except (TypeError, ValueError):
        return n_writers


def _writer_name(wid, n_writers):
    return '无条件(null)' if wid == n_writers else WRITER_NAMES.get(wid, f'书家 {wid}')


class Registry:
    """Keep all selected S4 models resident on the GPU for instant switching."""

    def __init__(self, paths, device):
        self.device = device
        self.paths = list(paths)
        self.lock = threading.Lock()
        self.model = None
        self.cfg = None
        self.ck = None
        self.current = None
        self.cache = {}

    def labels(self):
        return [MODEL_NAMES[Path(p).parent.parent.name] for p in self.paths]

    def load(self, path):
        if path in self.cache:
            self.model, self.cfg, self.ck = self.cache[path]
            self.current = path
            return self.model, self.cfg
        from src.unet.io import load
        model, cfg, ck = load(path, self.device, use_ema=True)
        dev_type = self.device.type if isinstance(self.device, torch.device) else str(self.device)
        if dev_type.startswith('cuda'):
            try:
                torch.set_float32_matmul_precision('high')
                model = _CompiledModel(torch.compile(model, mode='reduce-overhead'))
            except Exception as exc:                          # noqa: BLE001
                print(f'[warn] torch.compile skipped for {path}: {exc}')
        keep = dict(train_steps=ck.get('train_steps'),
                    decoder_ema=ck.get('decoder_ema') or ck.get('decoder'))
        del ck
        gc.collect()
        self.model, self.cfg, self.ck = model, cfg, keep
        self.current = path
        self.cache[path] = (model, cfg, keep)
        return model, cfg

    def warmup(self):
        """Warm up compiled UNet CUDA Graphs and lazy VAE so the first user click is fast."""
        if self.model is None or self.cfg is None:
            return
        dev_type = self.device.type if isinstance(self.device, torch.device) else str(self.device)
        if not dev_type.startswith('cuda'):
            return
        try:
            lc = int(getattr(self.cfg, 'latent_channels', 4))
            n_w = int(getattr(self.cfg, 'num_writers', 1))
            z = torch.zeros(1, lc, 32, 32, device=self.device)
            t = torch.full((1,), 500.0, device=self.device)
            yw = torch.tensor([n_w], device=self.device)
            ys = torch.tensor([0], device=self.device)
            g = torch.zeros(1, 1, 64, 64, device=self.device)
            with torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16):
                _ = self.model(z, t, yw, y_script=ys, g=g)
                _ = self.model(z, t, yw, y_script=ys, g=g)
            from src.eval.decoder import _get_vae
            sh = float(getattr(self.cfg, 'vae_shift_factor', 0.0) or 0.0)
            vae = _get_vae(self.device, str(getattr(self.cfg, 'vae_path', '') or ''), sh)
            base = getattr(vae, '_base', vae)
            with torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16):
                _ = base.decode(z)
            torch.cuda.synchronize()
        except Exception as exc:                                  # noqa: BLE001
            print(f'[warn] warmup failed: {exc}')

    def switch(self, label):
        """UI entry point. Returns (status, deployment defaults)."""
        if not label:
            return '未选择 checkpoint', DEFAULT_DEPLOY
        idx = self.labels().index(label) if label in self.labels() else None
        if idx is None:
            return f'未知 checkpoint: {label}', DEFAULT_DEPLOY
        path = self.paths[idx]
        self.load(path)
        return f'正在使用：{label}', dict(DEFAULT_DEPLOY)


@torch.no_grad()
def generate(reg, writer_label, script_id, steps, cfg_scale, seed, sampler, sde_gamma,
             char='用', raw_script_id=0):
    """Render ONE requested character.

    `script_id`     MODEL-internal id (0/1/2), passed to y_script. Kept as-is.
    `raw_script_id` ORIGINAL script id (0/3/8), used to look up the glyph store.
    `char`          a single Han character; store strict=True raises KeyError if absent.

    The extra two args are appended with defaults so the existing 8-positional-arg callers
    (tools/bundle/make_requirements.py, sweep_params.py, fidelity_check.py) keep working.
    The sampling loop below -- cfg!=1.0 unconditional branch, heun corrector, sde_gamma --
    is the previously fixed version and is intentionally untouched.
    """
    if reg.model is None:
        return None, '没有已加载的模型'
    try:
        cfg = reg.cfg
        n_writers = int(getattr(cfg, 'num_writers', 1))
        lc = int(getattr(cfg, 'latent_channels', 4))
        device = reg.device

        # Writer label -> id. "null" is the reserved slot at index num_writers, which is
        # how the model encodes "no writer condition"; it is always safe in range.
        wid = _writer_id(writer_label, n_writers)

        char = '' if char is None else str(char).strip()
        if len(char) != 1:
            return None, f'汉字必须是单个字符，收到 {char!r}（长度 {len(char)}）'
        raw_script_id = int(raw_script_id)
        script_id = int(script_id)

        # ---- real glyph condition (replaces the old synthetic rounded square) --------
        # store.get(raw, char): disk ink=255 -> png/255 -> ink≈1 float32 [1,64,64],
        # with eval_sigma=0.65 Gaussian blur applied. strict=True => KeyError on a miss;
        # NEVER fall back to a box.
        eval_sigma = float(getattr(cfg, 'std_soft_eval_sigma', 0.65) or 0.65)
        try:
            g = glyph_store().get(raw_script_id, char, sigma=eval_sigma)
        except KeyError:
            return None, f'字形库中没有「{char}」(书体原始 script_id={raw_script_id})'
        g = g.to(device=device, dtype=torch.float32)
        if g.dim() == 3:
            g = g.unsqueeze(0)          # [1,64,64] -> [1,1,64,64]

        gen = torch.Generator(device=device).manual_seed(int(seed))
        z = torch.randn(1, lc, 32, 32, device=device, generator=gen)

        total = int(steps)
        cfg_scale = float(cfg_scale)
        use_cfg = abs(cfg_scale - 1.0) > 1e-6
        shift = float(getattr(cfg, 'shift', 1.0) or 1.0)
        dev_type = device.type if isinstance(device, torch.device) else str(device)
        use_bf16 = dev_type.startswith('cuda')

        from contextlib import nullcontext
        ac_ctx = torch.autocast('cuda', dtype=torch.bfloat16) if use_bf16 else nullcontext()

        if not use_cfg:
            from src.loss.flow_matching import FlowMatching
            fm = FlowMatching(
                num_steps=total,
                sampler=str(sampler),
                sde_gamma=float(sde_gamma),
                shift=shift,
            )
            mk = {
                'y_callig': torch.tensor([wid], device=device),
                'y_script': torch.tensor([script_id], device=device),
                'g': g,
            }
            with ac_ctx:
                z = fm.ddim_sample_loop(
                    reg.model, (1, lc, 32, 32), x_T=z, model_kwargs=mk, device=device
                )
        else:
            s = torch.linspace(1.0, 0.0, total + 1, device=device)
            ts = s if shift == 1.0 else (shift * s / (1.0 + (shift - 1.0) * s))

            def velocity(z_in, t_val, writer_id, script):
                tt = torch.full((1,), float(t_val) * 1000.0, device=device)
                out = reg.model(z_in, tt, torch.tensor([writer_id], device=device),
                                y_script=torch.tensor([int(script)], device=device), g=g)
                return out[0] if isinstance(out, (tuple, list)) else out

            with ac_ctx:
                for i in range(total):
                    t_i = ts[i]
                    t_next = ts[i + 1]
                    dt = float(t_next - t_i)
                    v = velocity(z, t_i, wid, script_id)
                    v_u = velocity(z, t_i, n_writers, script_id)
                    v = v_u + cfg_scale * (v - v_u)
                    if sampler == 'heun':
                        z_pred = z + dt * v
                        v2 = velocity(z_pred, t_next, wid, script_id)
                        v2_u = velocity(z_pred, t_next, n_writers, script_id)
                        v2 = v2_u + cfg_scale * (v2 - v2_u)
                        z = z + dt * 0.5 * (v + v2)
                    else:
                        z = z + dt * v
                    if sde_gamma and i < total - 1:
                        z = z + float(sde_gamma) * abs(dt) ** 0.5 * torch.randn_like(z)

        sf = float(getattr(cfg, 'vae_scaling_factor', 0.18215) or 0.18215)
        sh = float(getattr(cfg, 'vae_shift_factor', 0.0) or 0.0)
        from src.eval.decoder import _get_vae
        vae = _get_vae(device, str(getattr(cfg, 'vae_path', '') or ''), sh)
        base = getattr(vae, '_base', vae)
        ck = reg.ck or {}
        off = ck.get('decoder_ema')
        if off is None:
            off = ck.get('decoder')
        if off is not None:
            try:
                base.decoder.load_state_dict(off, strict=True)
                note = 'decoder=ckpt'
            except Exception:                                 # noqa: BLE001
                note = 'decoder=eval_vae (ckpt decoder incompatible)'
        else:
            note = 'decoder=eval_vae'

        with ac_ctx:
            px = base.decode((z.float() / sf) + sh).sample.float().cpu()
        img = ((px[0].clamp(-1, 1) + 1) / 2).permute(1, 2, 0).numpy()
        arr = (img * 255).clip(0, 255).astype(np.uint8)
        return arr, (f'OK 字={char} 书体 raw={raw_script_id}/model={script_id} '
                     f'steps={steps} cfg={cfg_scale} sampler={sampler} '
                     f'seed={seed} writer={writer_label}(id={wid}) {note}')
    except Exception as e:                                    # noqa: BLE001
        traceback.print_exc()
        return None, f'生成失败：{type(e).__name__}: {e}'


def generate_sentence(reg, writer, script_id, steps, cfg_scale, seed, sampler, sde_gamma,
                      text, raw_script_id, progress):
    text = ' '.join(str(text).split())
    if not text:
        yield None, '请输入一句话', []
        return
    if len(text) > 32:
        yield None, '最多输入 32 个字符（含标点和空格）', []
        return
    glyphs = [ch for ch in text if not ch.isspace() and not unicodedata.category(ch).startswith('P')]
    if not glyphs:
        yield None, '请输入至少一个汉字', []
        return
    missing = set(glyph_store().missing((raw_script_id, ch) for ch in glyphs))
    available = sum((raw_script_id, ch) not in missing for ch in glyphs)
    if not available:
        yield None, f'当前书体没有这些字的 STD：{"、".join(sorted({ch for _, ch in missing}))}', list(glyphs)
        return

    cell, gap, pad = 256, 10, 24
    columns = min(8, len(text))
    rows = (len(text) + columns - 1) // columns
    canvas = Image.new('RGB', (2 * pad + columns * cell + (columns - 1) * gap,
                               2 * pad + rows * cell + (rows - 1) * gap), '#f5f0e7')
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.truetype('/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc', 76)
    for index, ch in enumerate(text):
        x = pad + (index % columns) * (cell + gap)
        y = pad + (index // columns) * (cell + gap)
        draw.rectangle((x, y, x + cell - 1, y + cell - 1), fill='#fffdfa', outline='#e4dbce')
        if ch.isspace():
            continue
        if unicodedata.category(ch).startswith('P'):
            draw.text((x + cell // 2, y + cell // 2), ch, font=font,
                      fill='#544c43', anchor='mm')
        elif (raw_script_id, ch) in missing:
            draw.text((x + cell // 2, y + cell // 2), '缺字', font=font,
                      fill='#a99b8b', anchor='mm')

    count = 0
    skipped = []
    for index, ch in enumerate(text):
        x = pad + (index % columns) * (cell + gap)
        y = pad + (index // columns) * (cell + gap)
        if ch.isspace() or unicodedata.category(ch).startswith('P'):
            continue
        if (raw_script_id, ch) in missing:
            skipped.append(ch)
            continue
        tile, message = generate(reg, writer, script_id, steps, cfg_scale, int(seed) + index,
                                 sampler, sde_gamma, char=ch, raw_script_id=raw_script_id)
        if tile is None:
            yield None, f'第 {index + 1} 字「{ch}」：{message}', skipped
            return
        if tile.shape != (cell, cell, 3):
            raise ValueError(f'Unexpected generated tile shape: {tile.shape}')
        canvas.paste(Image.fromarray(tile), (x, y))
        draw.rectangle((x, y, x + cell - 1, y + cell - 1), outline='#e4dbce')
        count += 1
        progress(count / available, desc=f'已生成 {count}/{available} 字')
        if count < available:
            yield (np.asarray(canvas),
                   f'正在生成 {count}/{available} 字 · {WRITER_NAMES[int(writer)]} / {SCRIPT_NAMES[raw_script_id]}（「{ch}」完成）',
                   list(skipped))
    note = f'；跳过缺字：{"、".join(skipped)}' if skipped else ''
    yield (np.asarray(canvas),
           f'已生成 {count} 字 · {WRITER_NAMES[int(writer)]} / {SCRIPT_NAMES[raw_script_id]}{note}',
           skipped)


# ---- RLHF scoring + persistence ------------------------------------------------------
def _score(v):
    """UI score (1-10 or '未评分') -> int|None. None is logged as JSON null."""
    if v is None:
        return None
    s = str(v).strip()
    if s in ('', '未评分', 'null', 'None', '0'):
        return None
    try:
        n = int(round(float(s)))
    except ValueError:
        return None
    return n if 1 <= n <= 10 else None


def save_rlhf(state, score_overall, score_correctness, score_style, root=None):
    """Persist the last render + one JSONL record under <bundle>/rlhf/.

    Module-level (not a Gradio closure) so it can be exercised by a one-off verification
    script. Returns a status string; never raises on a missing render. The directory is
    created on first save; filenames carry a microsecond timestamp + sequence so repeated
    saves never overwrite. Log is JSONL, one line per record, UTF-8, ensure_ascii=False.
    """
    if not state or state.get('image') is None:
        return '未保存：请先点「生成」得到一张图，再打分保存（当前没有可保存的生成图）。'
    base = Path(root) if root else ROOT
    d = base / RLHF_DIRNAME
    d.mkdir(parents=True, exist_ok=True)

    arr = np.asarray(state['image'], dtype=np.uint8)
    stamp = datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    seq = next(_SAVE_SEQ)
    img_name = f'{stamp}_{seq:04d}.png'
    Image.fromarray(arr).save(d / img_name, format='PNG')

    rec = dict(state.get('meta') or {})
    rec['timestamp'] = datetime.now().astimezone().isoformat(timespec='seconds')
    rec['image'] = img_name
    rec['score_overall'] = _score(score_overall)
    rec['score_char_correctness'] = _score(score_correctness)
    rec['score_style'] = _score(score_style)

    log = d / 'log.jsonl'
    with log.open('a', encoding='utf-8') as f:
        f.write(json.dumps(rec, ensure_ascii=False) + '\n')

    unset = [k for k in SCORE_KEYS if rec[k] is None]
    note = ('；未评分项记为 null：' + ', '.join(unset)) if unset else ''
    return f'已保存{note}\nPNG：{d / img_name}\n日志：{log}'


def _gate_subprocess(path, device):
    """Run check_one for ONE checkpoint in a fresh interpreter. Returns (ok, lines)."""
    here = str(Path(__file__).resolve().parents[2]).replace('\\', '/')
    ck = str(path).replace('\\', '/')
    tpl = (
        'import sys;'
        'sys.path.insert(0, __HERE__);'
        'from tools.gradio_ui.check_assets import check_one;'
        'r = check_one(__CKPT__, __DEV__, sample=False, mode="serve");'
        'print("OK" if r["ok"] else "FAIL");'
        'print(chr(10).join(r["problems"]))'
    )
    src = (tpl.replace('__HERE__', repr(here))
              .replace('__CKPT__', repr(ck))
              .replace('__DEV__', repr(device)))
    import subprocess
    pr = subprocess.run([sys.executable, '-c', src], capture_output=True, text=True)
    lines = pr.stdout.splitlines()
    ok = bool(lines) and lines[0] == 'OK'
    detail = lines[1:] if ok else (lines[1:] + pr.stderr.splitlines()[-4:])
    return ok, [l.strip() for l in detail if l.strip()]


def discover():
    pats = ('assets/abc_20261031/execution/runs/*/checkpoints/*.pt',
            'assets/style_matrix_20261027/matrix64/*/execution/runs/*/checkpoints/*.pt',
            'assets/d_20261101/runs/*/checkpoints/*.pt',
            'assets/p0_s4_ft/runs/*/checkpoints/*.pt',
            'assets/imported_ckpts/*.pt')
    out = []
    for pat in pats:
        out += sorted(str(p) for p in ROOT.glob(pat))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ckpt', default='', help='comma-separated checkpoint paths')
    ap.add_argument('--ckpt-scan', action='store_true', help='discover serveable checkpoints')
    ap.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    ap.add_argument('--port', type=int, default=7860)
    ap.add_argument('--share', action='store_true')
    ap.add_argument('--no-gate', action='store_true',
                    help='skip the per-checkpoint asset gate (the caller already ran it)')
    ap.add_argument('--smoke', action='store_true', help='generate once and exit')
    a = ap.parse_args()

    paths = [p for p in a.ckpt.split(',') if p.strip()] if a.ckpt else []
    if a.ckpt_scan:
        paths += discover()
    # Normalise to a path that exists, preferring bundle-relative but KEEPING absolute paths
    # outside it. An earlier version called relative_to(ROOT) unconditionally, which raises
    # for any checkpoint outside the bundle -- including a symlink that resolves elsewhere,
    # which is exactly how the 4090 validation run was staged.
    norm = []
    for p in paths:
        pp = Path(p)
        if not pp.is_absolute():
            pp = Path.cwd() / pp
        try:
            norm.append(str(pp.resolve().relative_to(ROOT.resolve())))
        except ValueError:
            norm.append(str(pp.resolve()))
    paths = norm
    if not paths:
        print('no checkpoints given; use --ckpt or --ckpt-scan')
        return 2

    print(f'device={a.device}')
    ready = []
    if a.no_gate:
        # The caller already validated these in separate processes.
        ready = list(paths)
        print('  gate skipped (--no-gate): caller verified these checkpoints')
    for p in ([] if a.no_gate else paths):
        # Validate each checkpoint in a FRESH interpreter. In-process, every check leaves
        # ~5 GiB of checkpoint dict behind (ema + delta + optimizer) and the second or third
        # one dies with DefaultCPUAllocator OOM. A subprocess exit is the only reclaim we can
        # count on, and the server itself must start with a clean heap anyway.
        ok, detail = _gate_subprocess(p, a.device)
        if ok:
            print(f'  OK   {p}')
            ready.append(p)
        else:
            print(f'  SKIP {p}')
            for ln in detail:
                print(f'         {ln}')
    if not ready:
        print('\nnone of the given checkpoints are serveable -- see problems above')
        return 1

    reg = Registry(ready, a.device)
    for path in ready:
        reg.load(path)
        reg.warmup()
        if a.device == 'cuda':
            print(f'resident {path}: {torch.cuda.memory_allocated() / 2**20:.0f} MiB allocated')
    status, dep = reg.switch(reg.labels()[-1])
    print(status)

    if a.smoke:
        # Exercise the SHIPPING default (named writer + cfg!=1.0), so smoke covers the
        # unconditional CFG branch rather than only the null-writer no-op path.
        img, msg = generate(reg, 1, 1, 8, float(dep['cfg']), 0,
                            str(dep['sampler']), float(dep['sde_gamma']),
                            char='用', raw_script_id=3)
        print(f'[smoke] {msg}')
        return 0 if img is not None else 1

    n_w = int(getattr(reg.cfg, 'num_writers', 10) or 10)
    w_choices = writer_choices(n_w)
    default_writer = 1
    s_choices = script_choices(default_writer)
    default_raw = '3'
    score_choices = ['未评分'] + [str(i) for i in range(1, 11)]

    with gr.Blocks(title='书法生成 · 句幅') as demo:
        gr.HTML('<div class="hero"><h1>书法句幅</h1>'
                '<p>选书法家与书体，输入一句话；逐字生成，自动排成字幅。</p></div>')
        with gr.Row():
            with gr.Column(scale=5, elem_classes='paper-panel'):
                gr.Markdown('### 写什么')
                writer_in = gr.Radio(w_choices, value=default_writer, label='书法家', elem_id='writer-radio')
                script_in = gr.Radio(s_choices, value=default_raw, label='支持的书体', elem_id='script-radio')
                text_in = gr.Textbox(value='飞流直下三千尺。', label='一句话', lines=2,
                                     placeholder='输入 1–32 个字符，支持常见标点')
                auto_trad_in = gr.Checkbox(value=True, label='自动转繁体（对齐训练分布）')
            with gr.Column(scale=4, elem_classes='paper-panel'):
                gr.Markdown('### 用哪组模型')
                ck_in = gr.Radio(reg.labels(), value=reg.labels()[-1], label='模型')
                switch_btn = gr.Button('切换模型', variant='secondary')
                with gr.Accordion('采样参数', open=False):
                    seed_in = gr.Number(value=0, label='Seed', precision=0)
                    steps_in = gr.Slider(2, 100, value=int(dep['steps']), step=1, label='采样步数')
                    cfg_in = gr.Slider(0.0, 4.0, value=float(dep['cfg']), step=0.1, label='CFG')
                    sampler_in = gr.Radio(list(SAMPLERS), value=dep['sampler'], label='采样器')
                    sde_in = gr.Slider(0.0, 1.0, value=float(dep['sde_gamma']), step=0.05,
                                       label='SDE gamma')
        btn = gr.Button('生成句幅', variant='primary', elem_id='generate-sentence')
        st_out = gr.Textbox(value=status, label='状态', interactive=False, lines=2)
        with gr.Column(elem_classes='result-panel'):
            gr.Markdown('### 作品')
            img_out = gr.Image(label='整句结果', type='numpy', image_mode='RGBA', format='png',
                               elem_id='sentence-output')
        gen_state = gr.State(value=None)
        ar_state = gr.State(value=None)
        poll_timer = gr.Timer(value=0.25, active=False)

        with gr.Accordion('评价与保存', open=False):
            gr.Markdown('为整句作品评分，保存当前图片与生成参数。')
            with gr.Row():
                score_overall = gr.Radio(score_choices, value='未评分', label='整体')
                score_correct = gr.Radio(score_choices, value='未评分', label='字正确性')
                score_style = gr.Radio(score_choices, value='未评分', label='书法家风格')
            save_btn = gr.Button('保存本次', variant='secondary')

        def _switch(label):
            with reg.lock:
                s, d = reg.switch(label)
            nw = int(getattr(reg.cfg, 'num_writers', 10) or 10)
            return (s, gr.update(value=int(d['steps'])), gr.update(value=float(d['cfg'])),
                    gr.update(choices=writer_choices(nw), value=default_writer),
                    gr.update(choices=script_choices(default_writer), value=default_raw))

        def _writer_change(writer):
            choices = script_choices(int(writer))
            value = default_raw if default_raw in dict(choices).values() else choices[0][1]
            return gr.update(choices=choices, value=value)

        def _start_ar(text, raw_script, writer, seed, steps, cfg, sampler, sde,
                      auto_trad=True):
            try:
                raw_text = '' if text is None else str(text).strip()
                text = _to_traditional(raw_text) if auto_trad else raw_text
                try:
                    wid_int = int(writer)
                except (TypeError, ValueError):
                    wid_int = 1
                if wid_int not in SUPPORTED_SCRIPTS:
                    return None, f'不支持的书法家 ID：{writer}', None, '', gr.Timer(active=False)
                try:
                    raw = int(raw_script)
                except (TypeError, ValueError):
                    raw = SUPPORTED_SCRIPTS[wid_int][0]
                if raw not in SUPPORTED_SCRIPTS[wid_int]:
                    return None, f'{WRITER_NAMES.get(wid_int, wid_int)}不支持{SCRIPT_NAMES.get(raw, raw)}', None, '', gr.Timer(active=False)
                steps_i = max(1, min(100, int(round(float(steps or 50)))))
                cfg_f = max(0.0, min(10.0, float(1.0 if cfg is None else cfg)))
                seed_i = int(round(float(seed or 0)))
                sde_f = max(0.0, min(2.0, float(0.0 if sde is None else sde)))
                sampler_s = str(sampler) if sampler in SAMPLERS else 'heun'

                text_norm = ' '.join(str(text).split())
                if not text_norm:
                    return None, '请输入一句话', None, '', gr.Timer(active=False)
                if len(text_norm) > 32:
                    return None, '最多输入 32 个字符（含标点和空格）', None, '', gr.Timer(active=False)
                glyphs = [ch for ch in text_norm if not ch.isspace() and not unicodedata.category(ch).startswith('P')]
                if not glyphs:
                    return None, '请输入至少一个汉字', None, '', gr.Timer(active=False)
                missing = set(glyph_store().missing((raw, ch) for ch in glyphs))
                available = sum((raw, ch) not in missing for ch in glyphs)
                if not available:
                    return None, f'当前书体没有这些字的 STD：{"、".join(sorted({ch for _, ch in missing}))}', None, '', gr.Timer(active=False)

                internal = script_internal(raw)
                wid = _writer_id(wid_int, n_w)
                cell, gap, pad = 256, 10, 24
                columns = min(8, len(text_norm))
                rows = (len(text_norm) + columns - 1) // columns
                canvas = Image.new('RGBA', (2 * pad + columns * cell + (columns - 1) * gap,
                                            2 * pad + rows * cell + (rows - 1) * gap), (0, 0, 0, 0))
                draw = ImageDraw.Draw(canvas)
                font = ImageFont.truetype('/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc', 76)
                todo = []
                skipped = []
                for index, ch in enumerate(text_norm):
                    x = pad + (index % columns) * (cell + gap)
                    y = pad + (index // columns) * (cell + gap)
                    if ch.isspace():
                        continue
                    if unicodedata.category(ch).startswith('P'):
                        draw.text((x + cell // 2, y + cell // 2), ch, font=font,
                                  fill=(84, 76, 67, 255), anchor='mm')
                    elif (raw, ch) in missing:
                        draw.text((x + cell // 2, y + cell // 2), '缺字', font=font,
                                  fill=(169, 155, 139, 180), anchor='mm')
                        skipped.append(ch)
                    else:
                        todo.append(index)

                rid = next(_RUN_SEQ)
                arr = np.asarray(canvas)
                meta = {
                    'ckpt': str(reg.current),
                    'original_text': raw_text,
                    'text': text_norm,
                    'char': text_norm,
                    'auto_trad': bool(auto_trad),
                    'glyph_count': len(todo),
                    'skipped_chars': skipped,
                    'writer_name': _writer_name(wid, n_w),
                    'writer_id': wid,
                    'script_name': SCRIPT_NAMES.get(raw, '书体'),
                    'script_raw_id': raw,
                    'raw_script_id': raw,
                    'script_internal_id': internal,
                    'script_id': internal,
                    'seed': seed_i,
                    'steps': steps_i,
                    'cfg': cfg_f,
                    'sampler': sampler_s,
                    'sde_gamma': sde_f,
                }
                with _RUNS_LOCK:
                    _RUNS[rid] = {
                        'run_id': rid,
                        'ver': 0,
                        'done': False,
                        'error': None,
                        'image': arr,
                        'status': f'开始生成 0/{len(todo)} 字 · {WRITER_NAMES[wid_int]} / {SCRIPT_NAMES[raw]}',
                        'meta': meta,
                    }

                def _worker():
                    try:
                        cur_canvas = Image.fromarray(arr, mode='RGBA')
                        for pos_idx, index in enumerate(todo, 1):
                            ch = text_norm[index]
                            with reg.lock:
                                current = reg.current
                                tile, message = generate(
                                    reg, wid_int, internal, steps_i,
                                    cfg_f, seed_i + index,
                                    sampler_s, sde_f,
                                    char=ch, raw_script_id=raw
                                )
                            if tile is None:
                                with _RUNS_LOCK:
                                    rec = _RUNS.get(rid)
                                    if rec is not None:
                                        rec['error'] = f'第 {index + 1} 字「{ch}」：{message}'
                                        rec['done'] = True
                                return
                            if tile.shape != (cell, cell, 3):
                                raise ValueError(f'Unexpected generated tile shape: {tile.shape}')
                            x = pad + (index % columns) * (cell + gap)
                            y = pad + (index // columns) * (cell + gap)
                            tile_rgba = Image.fromarray(_tile_to_rgba(tile), mode='RGBA')
                            cur_canvas.paste(tile_rgba, (x, y), tile_rgba)
                            out_arr = np.asarray(cur_canvas)
                            if pos_idx < len(todo):
                                st_msg = f'正在生成 {pos_idx}/{len(todo)} 字 · {WRITER_NAMES[wid_int]} / {SCRIPT_NAMES[raw]}（「{ch}」完成）'
                            else:
                                note = f'；跳过缺字：{"、".join(skipped)}' if skipped else ''
                                st_msg = f'已生成 {len(todo)} 字 · {WRITER_NAMES[wid_int]} / {SCRIPT_NAMES[raw]}{note}'
                            with _RUNS_LOCK:
                                rec = _RUNS.get(rid)
                                if rec is None:
                                    return
                                rec['image'] = out_arr
                                rec['status'] = st_msg
                                rec['ver'] += 1
                                rec['meta']['ckpt'] = str(current)
                                if pos_idx == len(todo):
                                    rec['done'] = True
                    except Exception as exc:                    # noqa: BLE001
                        traceback.print_exc()
                        with _RUNS_LOCK:
                            rec = _RUNS.get(rid)
                            if rec is not None:
                                rec['error'] = f'生成异常：{type(exc).__name__}: {exc}'
                                rec['done'] = True

                threading.Thread(target=_worker, daemon=True).start()
                init_state = dict(image=arr, meta=meta)
                return (arr, f'开始生成 0/{len(todo)} 字 · {WRITER_NAMES[wid_int]} / {SCRIPT_NAMES[raw]}',
                        init_state, {'run_id': rid, 'seen_ver': 0}, gr.Timer(active=True))
            except Exception as e:                                # noqa: BLE001
                traceback.print_exc()
                return None, f'生成异常：{type(e).__name__}: {e}', None, None, gr.Timer(active=False)

        def _poll_ar(ar_st):
            if not ar_st:
                return gr.skip(), gr.skip(), gr.skip(), None, gr.Timer(active=False)
            rid = ar_st['run_id']
            seen = ar_st['seen_ver']
            with _RUNS_LOCK:
                rec = _RUNS.get(rid)
                if rec is None:
                    return gr.skip(), gr.skip(), gr.skip(), None, gr.Timer(active=False)
                err = rec['error']
                done = rec['done']
                ver = rec['ver']
                img = rec['image']
                st = rec['status']
                meta = dict(rec['meta'])
                if done:
                    _RUNS.pop(rid, None)
            if err:
                return gr.skip(), err, gr.skip(), None, gr.Timer(active=False)
            if done:
                return img, st, dict(image=img, meta=meta), None, gr.Timer(active=False)
            if ver != seen:
                return img, st, dict(image=img, meta=meta), {'run_id': rid, 'seen_ver': ver}, gr.skip()
            return gr.skip(), gr.skip(), gr.skip(), gr.skip(), gr.skip()

        def _on_save(state, s1, s2, s3):
            return save_rlhf(state, s1, s2, s3)

        writer_in.change(_writer_change, [writer_in], [script_in], queue=False)
        switch_btn.click(_switch, [ck_in], [st_out, steps_in, cfg_in, writer_in, script_in], queue=False)
        btn.click(_start_ar,
                  [text_in, script_in, writer_in, seed_in, steps_in, cfg_in,
                   sampler_in, sde_in, auto_trad_in],
                  [img_out, st_out, gen_state, ar_state, poll_timer],
                  queue=False,
                  show_progress='hidden')
        poll_timer.tick(_poll_ar,
                        [ar_state],
                        [img_out, st_out, gen_state, ar_state, poll_timer],
                        queue=False,
                        show_progress='hidden')
        save_btn.click(_on_save,
                       [gen_state, score_overall, score_correct, score_style],
                       [st_out], queue=False)

    demo.launch(
        server_name='0.0.0.0',
        server_port=a.port,
        share=a.share,
        theme=build_theme(),
        css=PAGE_CSS,
        head=PAGE_HEAD,
        js=PAGE_JS,
    )
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
