from PIL import Image, ImageDraw, ImageFont
from .diagnose import tiles, clean, out, rows

font = ImageFont.truetype("C:/Windows/Fonts/msyh.ttc", 20)
base = tiles("output")
guided = tiles("cfg2.0")
variants = [
    ("训练参考", tiles("refs")),
    ("原图 CFG 1", base),
    ("CFG 1 + CV5", [clean(x, 5) for x in base]),
    ("CFG 1.5", tiles("cfg1.5")),
    ("CFG 1.5 + CV3", [clean(x, 3) for x in tiles("cfg1.5")]),
    ("CFG 2", guided),
    ("CFG 2 + CV3", [clean(x, 3) for x in guided]),
]
sheet = Image.new("RGB", (1420, 1790), "#ebf1f5")
d = ImageDraw.Draw(sheet)
for i, idx in enumerate([0, 8, 16, 24, 40, 96, 100, 119, 128, 152]):
    y = 50 + i * 174
    d.text((12, y + 50), rows[idx][2].replace("_", " "), fill="#12304d", font=font)
    d.text((38, y + 86), rows[idx][1], fill="#12304d", font=font)
    for col, (name, group) in enumerate(variants):
        x = 124 + col * 185
        if i == 0:
            d.text((x + 80, 25), name, font=font, fill="#005b55", anchor="mm")
        sheet.paste(Image.fromarray(group[idx]).resize((168, 168), Image.Resampling.LANCZOS), (x, y))
sheet.save(out / "compare.png")
for scale, diam in ((1.5, 3), (2.0, 3)):
    guided = tiles(f"cfg{scale:.1f}")
    sheet = Image.new("RGB", (1500, 3750), "#e9eff4")
    d = ImageDraw.Draw(sheet)
    d.text(
        (750, 39),
        f"clean7   /   50K EMA     ·     CFG {scale:g}     ·     去杂点 + {diam}×{diam} 椭圆闭运算     ·     Heun 50",
        font=font,
        fill="#17384a",
        anchor="mm",
    )
    for i, pic in enumerate(guided):
        x, y = 56 + i % 8 * 180, 110 + i // 8 * 182
        if i < 8:
            d.text((x + 88, 85), rows[i][2].replace("_", " · "), font=font, fill="#146555", anchor="mm")
        if i % 8 == 0:
            d.text((28, y + 88), rows[i][1], font=font, fill="#17384a", anchor="mm")
        sheet.paste(Image.fromarray(clean(pic, diam)).resize((176, 176), Image.Resampling.LANCZOS), (x, y))
    sheet.save(out / f"cfg{scale:g}_cv{diam}.png")
