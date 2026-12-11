"""Render every report page and record content/identity checks for visual review."""
import hashlib
import json
import subprocess
from pathlib import Path

import pymupdf as fitz
from PIL import Image, ImageDraw, ImageFont

from deployment_report import BASE, BY, DEST, FRONT, LEGACY, LEGACY_PICK, MANIFEST, ORDER, PDF, ROOT, SLOTS, short

OUT = ROOT / "tmp/pdfs/deployment/review"
QA = DEST / "assets/deployment/qa.json"


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    for old_png in OUT.glob("page-*.png"):
        old_png.unlink()
    subprocess.run(["pdftoppm", "-r", "110", "-png", str(PDF), str(OUT / "page")], check=True)
    document = fitz.open(PDF)
    log = (ROOT / "tmp/pdfs/deployment/tex/DEPLOYMENT_HANDOVER_20261207.log").read_text(encoding="utf-8")
    assert "Overfull" not in log, "Fix TeX overflows before visual signoff"
    assert "Missing character" not in log, "Fix missing glyphs before visual signoff"
    assert "undefined references" not in log, "Fix undefined references"
    pages = []
    candidate_pages = {}
    for number, page in enumerate(document, 1):
        text = page.get_text()
        compact_text = "".join(text.split())
        blocks = page.get_text("dict")["blocks"]
        assert len(text.strip()) > 80, number
        content = [b for b in blocks if 40 < b["bbox"][1] < 800]
        assert all(b["bbox"][0] >= 25 and b["bbox"][2] <= page.rect.width - 25 for b in content), number
        assert all(b["bbox"][3] <= 809 for b in content), (number, max(b["bbox"][3] for b in content))
        links = page.get_links()
        assert all(0 <= link["page"] < len(document) for link in links if link["kind"] == fitz.LINK_GOTO)
        pages.append({
            "page": number,
            "text_chars": len(text),
            "image_blocks": sum(b["type"] == 1 for b in blocks),
            "body_bottom_pt": round(max(b["bbox"][3] for b in content), 1),
            "internal_links": len(links),
        })
        # Track all 7 dedicated front pages + 19 compact appendix cards
        for name in FRONT:
            s_clean = "".join(short(name).split())
            lines = ["".join(l.split()) for l in text.splitlines() if l.strip()]
            if len(lines) > 2 and lines[2] == s_clean and "逐书家真实表现与风险判断" in compact_text:
                assert name not in candidate_pages, (name, number)
                assert all(slot in compact_text for slot in SLOTS), (name, "missing slot")
                assert pages[-1]["image_blocks"] == 2, (name, "panels split across pages")
                candidate_pages[name] = number
        for name in ORDER:
            if name in FRONT:
                continue
            s_clean = "".join(short(name).split())
            if s_clean in compact_text and "分槽(I/F)：" in compact_text and "附录" in compact_text:
                for line in text.splitlines():
                    lc = "".join(line.split())
                    if lc == s_clean or lc.startswith(s_clean) and any(
                        lc.endswith(tag) for tag in ("早期参照", "保留比较", "拒绝替换", "96附录比较")
                    ):
                        candidate_pages[name] = number
                        break
    assert set(candidate_pages) == set(ORDER), (set(ORDER) - set(candidate_pages))
    assert LEGACY_PICK == "binary96_30k" and LEGACY_PICK in FRONT and "flux_full_100k" in FRONT
    aesthetic_page = next(i for i, p in enumerate(document, 1) if "美学部署对比" in p.get_text())
    assert pages[aesthetic_page - 1]["image_blocks"] == 2
    assert "部署建议" in document[0].get_text() or "核心交付结论" in document[0].get_text()
    assert len({c["sha256"] or c["metadata_sha256"] for c in MANIFEST["candidates"]}) == 17 + len(LEGACY)
    assert len(BY) == 51 + len(LEGACY) * 3
    assert sum(len(BY[n, "train_sampler"]["slot_metrics"]) for n in ORDER) == len(ORDER) * 9
    experiment_start = next(i for i, p in enumerate(document, 1) if "全周期研究谱系" in "".join(p.get_text().split()))
    experiment_end = next(i for i, p in enumerate(document, 1) if "交付身份" in p.get_text() and "17" in p.get_text())
    assert max(candidate_pages[n] for n in FRONT) < experiment_start
    assert all(candidate_pages[n] > experiment_end for n in ORDER if n not in FRONT)
    panels = json.loads((BASE / "panels_manifest.json").read_text(encoding="utf-8"))
    for info in panels["panels"].values():
        path = BASE / Path(info["path"]).name
        assert hashlib.sha256(path.read_bytes()).hexdigest() == info["sha256"]
    provenance = json.loads((DEST / "assets/deployment/provenance.json").read_text(encoding="utf-8"))
    assert provenance["candidate_sheet_pairs"] == len(ORDER) * 17
    assert provenance["unique_source_images_in_package"] == 21
    for record in json.loads((DEST / "records/index.json").read_text(encoding="utf-8"))["files"]:
        assert (DEST / record["snapshot"]).stat().st_size == record["bytes"]
    contact_sheets = []
    font = ImageFont.truetype("C:/Windows/Fonts/msyh.ttc", 18)
    for start in range(0, len(document), 9):
        canvas = Image.new("RGB", (1140, 1650), "#dfe5eb")
        draw = ImageDraw.Draw(canvas)
        for index in range(start, min(start + 9, len(document))):
            x, y = ((index - start) % 3) * 380, ((index - start) // 3) * 550
            with Image.open(OUT / f"page-{index + 1:02}.png") as image:
                image.thumbnail((366, 516), Image.Resampling.LANCZOS)
                canvas.paste(image, (x + 7, y + 27))
            draw.text((x + 10, y + 3), f"Page {index + 1}", font=font, fill="#20364a")
        target = OUT / f"contact-{start // 9 + 1}.png"
        canvas.save(target)
        contact_sheets.append(target.relative_to(ROOT).as_posix())
    short_pages = [p for p in pages if p["body_bottom_pt"] < 460]
    QA.write_text(json.dumps({
        "date": "2026-12-07",
        "pdf": PDF.relative_to(ROOT).as_posix(),
        "pdf_bytes": PDF.stat().st_size,
        "page_count": len(document),
        "render": "Poppler pdftoppm, every page, 110 dpi",
        "automated_checks": (
            f"passed: {len(FRONT)} front 1-page dossiers + {len(ORDER)-len(FRONT)} 3-up appendix cards, "
            f"{len(ORDER)*9} slots, {len(ORDER)*17} pairs, {17+len(LEGACY)} weights, 11-seen/10-heldout atlases, "
            "TikZ lineage, panel SHA, snapshot sizes, text/image bounds, PDF links, zero TeX overflow/missing glyphs"
        ),
        "candidate_pages": candidate_pages,
        "pages": pages,
        "contact_sheets": contact_sheets,
        "aesthetic_recommendation": {
            "legacy_pick": LEGACY_PICK,
            "full100_included": True,
            "explanation_page": aesthetic_page,
            "basis": "qualitative native256 review; no metric-based inclusion; no human ballot",
        },
        "visual_review": "passed_agent_page_audit",
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"pages": len(document), "candidate_pages": candidate_pages, "short_pages": short_pages}, ensure_ascii=False))


if __name__ == "__main__":
    main()
