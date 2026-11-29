# -*- coding: utf-8 -*-
"""Render the pure-clean 22.5k poster from the exported sample set (assets/pure_poster_22500)."""
import json
import sys
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / 'assets/pure_poster_22500/pure_poster_22500'
V4 = ROOT / 'assets/pure_poster_22500/v4_20k_imgs'
CLEAN40 = ROOT / 'assets/pure_poster_22500/clean40_imgs'


def font(size, bold=False):
    name = 'C:/Windows/Fonts/msyhbd.ttc' if bold else 'C:/Windows/Fonts/msyh.ttc'
    return ImageFont.truetype(name, size)


def render():
    manifest = json.loads((SRC / 'manifest.json').read_text(encoding='utf-8'))
    samples = manifest['samples']
    cell, gap, label, margin = 224, 12, 195, 38
    header, row_height = 250, 244
    columns = [('GT', 'gt'), ('旧数据@20k', 'v4'), ('V5@60k', 'v5'), ('clean@40k', 'clean40')]
    width = margin * 2 + label + len(columns) * cell + (len(columns) - 1) * gap
    height = header + len(samples) * row_height + 95
    image = Image.new('RGB', (width, height), '#f3f5f8')
    draw = ImageDraw.Draw(image)
    draw.text((margin, 27), 'pure-clean S4 scratch · 40k vs 旧数据线 · 固定 20 字', font=font(44, True), fill='#152238')
    draw.text((margin, 92), '8 位书法家  |  同一样本、同一输入条件  |  eval200（训练外测试集）', font=font(24), fill='#536175')
    draw.text((margin, 130), 'eval200fix n=200：V5@60k ssim 0.5211 / lpips 0.4304 / frag 1.172    '
                             'clean@40k ssim 0.5165 / lpips 0.4403 / frag 1.706（scratch 80% 预算）',
              font=font(21), fill='#34445b')
    for col, (title, _) in enumerate(columns):
        x = margin + label + col * (cell + gap)
        draw.text((x + (cell - draw.textlength(title, font=font(28))) / 2, 186), title, font=font(28), fill='#152238')
    for number, row in enumerate(samples):
        y = header + number * row_height
        writer, script, char, ident = row['calligrapher'], row['script'], row['character'], row['img_id']
        draw.text((margin, y + 26), writer, font=font(32), fill='#152238')
        draw.text((margin, y + 80), f'{script}书 · {char}', font=font(28), fill='#34445b')
        draw.text((margin, y + 132), f'#{ident}', font=font(19), fill='#65748b')
        for col, (_, prefix) in enumerate(columns):
            x = margin + label + col * (cell + gap)
            base = {'v4': V4, 'clean40': CLEAN40}.get(prefix, SRC)
            with Image.open(base / f'{prefix}_{row["index"]}.png') as sample:
                tile = sample.convert('RGB').resize((cell, cell), Image.Resampling.LANCZOS)
            image.paste(tile, (x, y))
            draw.rectangle((x, y, x + cell, y + cell), outline='#ccd3df', width=1)
        if number < len(samples) - 1 and writer != samples[number + 1]['calligrapher']:
            draw.line((margin, y + row_height - 10, width - margin, y + row_height - 10), fill='#aab7c9', width=2)
    draw.text((margin, height - 62), '清洗数据从头预训（57,170 Klein 清洗 + 11,214 flux）·  旧数据@20k = V4 线 20k 步（V5 由其 40k 续训）·  GT 为评测真值。',
              font=font(21), fill='#536175')
    output = ROOT / 'assets/pure_clean_poster_40k.png'
    image.save(output)
    print(output, image.size)


if __name__ == '__main__':
    sys.exit(render())
