"""Render downloaded Top8 samples without changing the source images."""
import argparse
import json
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont, ImageOps

parser = argparse.ArgumentParser()
parser.add_argument('directory', type=Path)
args = parser.parse_args()
items = json.loads((args.directory / 'samples.json').read_text(encoding='utf-8'))
font = ImageFont.truetype('C:/Windows/Fonts/msyh.ttc', 23)
small = ImageFont.truetype('C:/Windows/Fonts/msyh.ttc', 17)
canvas = Image.new('RGB', (1100, 1680), '#eeeeee')
draw = ImageDraw.Draw(canvas)
for index, item in enumerate(items):
    row, col = divmod(index, 6)
    x, y = 110 + col * 164, 10 + row * 208
    if col == 0:
        draw.text((8, y + 70), item['author'], fill='#222222', font=font)
    source = args.directory / 'samples' / item['author'] / ('%02d.png' % col)
    with Image.open(source) as image:
        thumb = ImageOps.contain(image.convert('RGB'), (152, 152))
        canvas.paste(thumb, (x + (152 - thumb.width) // 2, y + (152 - thumb.height) // 2))
    label = ','.join(item['char'])[:10]
    draw.text((x, y + 156), label, fill='#222222', font=font)
    draw.text((x, y + 184), ','.join(item['script'])[:12], fill='#555555', font=small)
canvas.save(args.directory / 'samples_contact_sheet.png')
html = '<!doctype html><html><meta charset="utf-8"><style>img{max-width:100%;height:auto;display:block}</style><img src="' + str((args.directory / 'samples_contact_sheet.png').resolve()) + '" alt="Top8 每位书家随机抽取六张原始图片"></html>'
(args.directory / 'preview.html').write_text(html, encoding='utf-8')
