"""Classify existing research documents without moving or deleting source files."""

import csv
import hashlib
import json
import xml.etree.ElementTree as ET
from collections import Counter
from pathlib import Path

from PIL import Image


ROOT = Path(__file__).resolve().parents[4]
OUTPUT = ROOT / "docs/archive/catalog.csv"
IMAGE_OUTPUT = ROOT / "docs/archive/image_inventory.json"
IMAGE_ROOTS = ("docs", "ANALYSIS", "assets/posters", "assets/milestones_posters", "assets/milestones_samples", "assets/posttrain_1203")
EXTENSIONS = {".md", ".pdf", ".ppt", ".pptx"}
IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".svg", ".webp"}
EXCLUDED_PARTS = {".git", "_upload", "__pycache__", ".venv", "venv", "node_modules", "tmp"}


def classify(path):
    p = path.relative_to(ROOT).as_posix().lower()
    if p in {"readme.md", "docs/readme.md", "docs/archive/readme.md", "agents.md", "data.md", "disk.md"}:
        return "A normative/current guide", "Method or stable operations entry point; retain authoritative location."
    if p.startswith(("assets/", "results/", "exp-std/", "final_images/", "final_imgs_256/", "ref/", "labels/", "data/")) or "/raw/" in p or "/eval_imgs/" in p or p.endswith((".pdf", ".pptx", ".ppt")):
        return "F evidence/artifact", "Evidence or presentation artifact; retain identity and link from its audit or experiment."
    if p in {"training.md", "ckpts.md", "state.md", "current.md"} or (p.startswith(("docs/1201/", "docs/122/", "docs/125/")) and any(token in p for token in ("status", "recent", "progress", "queue", "attribution", "next", "run"))):
        return "E plan/status snapshot", "Dated execution or status snapshot; link its evidence to the run ledger and retain source chronology."
    if any(token in p for token in ("plan", "handover", "handoff", "status", "progress", "snapshot", "queue", "schedule")):
        return "E plan/status snapshot", "Time-bound plan or execution snapshot; mark date/status and link it from the run ledger."
    if p.startswith(("docs/archive/", "archive/")) or "/legacy/" in p:
        return "C superseded/historical", "Historical source already archived or legacy; preserve for traceability and link a current synthesis."
    if p.startswith("docs/method/") and "/evidence/" not in p:
        return "A normative/current guide", "Maintained method synthesis or navigation; original evidence remains authoritative for factual claims."
    if any(token in p for token in ("experiments/", "analysis/", "report", "result", "diagnos", "audit", "review")):
        return "B independent report/audit", "Distinct experiment or evidence report; retain report and link it from the relevant method chapter."
    if "/tools/" in p or p.startswith(("tools/", "scripts/")):
        return "B tool documentation", "Operator or tool usage documentation; retain alongside the referenced implementation."
    if p.endswith(".md"):
        return "B project/history document", "Keep as dated or module-specific source; link to normalized method knowledge base."
    return "E other historical document", "Retain path until semantic duplicate and link update are verified."


def current_target(path, category):
    p = path.relative_to(ROOT).as_posix()
    if p.startswith("docs/method/"):
        return p
    if p.startswith("docs/122/") or p.startswith("docs/125/"):
        return "docs/method/research/results.md; docs/method/research/objectives.md"
    if p.startswith("docs/1028/") or p.startswith("ANALYSIS/style_repr_injection_matrix"):
        return "docs/method/models/unet.md; docs/method/research/results.md"
    if p.startswith("docs/1031/") or p.startswith("rescue_4090_20261105/"):
        return "docs/method/training/pretrain.md; docs/method/evidence/transfer_engineering_audit.md"
    if p.startswith(("docs/107/", "docs/108/", "docs/data/", "Data.md")):
        return "docs/method/data.md; docs/method/evidence/data_evaluation_audit.md"
    if "vae" in p:
        return "docs/method/models/vae.md"
    if "experiment" in p or "analysis/" in p:
        return "docs/method/experiments.md; docs/method/research/history.md"
    if category.startswith("F"):
        return "docs/method/evidence/README.md"
    return "README.md; docs/method/README.md"


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def image_category(path):
    value = path.as_posix().lower()
    if any(part in value for part in ("/eval_imgs/", "/eval_samples/", "/samples/", "/milestones_samples/")):
        return "per-sample rendered/evaluation image"
    if "poster" in path.name.lower() or "/posters" in value or "/figures/" in value:
        return "poster/figure visual evidence"
    return "documentation/analysis image; role requires source context"


def build_image_inventory():
    images = set()
    for root_name in IMAGE_ROOTS:
        base = ROOT / root_name
        if not base.is_dir():
            continue
        images.update(path for path in base.rglob("*") if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS)
    images = sorted(path for path in images if not EXCLUDED_PARTS.intersection(path.parts)
                    and not path.is_relative_to(ROOT / "docs/method/figures"))
    rows = []
    for path in images:
        metadata = {}
        if path.suffix.lower() == ".svg":
            attributes = ET.parse(path).getroot().attrib
            dimensions = None
            metadata["svg_viewport"] = {key: attributes[key] for key in ("width", "height", "viewBox") if key in attributes}
        else:
            with Image.open(path) as image:
                dimensions = list(image.size)
        rows.append({"path": path.relative_to(ROOT).as_posix(), "extension": path.suffix.lower(),
                     "category": image_category(path), "dimensions": dimensions,
                     "bytes": path.stat().st_size, "sha256": sha256(path), **metadata})
    IMAGE_OUTPUT.write_text(json.dumps({"scope_roots": list(IMAGE_ROOTS), "count": len(rows),
        "scope_exclusions": ["docs/method/figures", *sorted(EXCLUDED_PARTS)],
        "scope_note": "All supported images under the listed roots, including docs/1031/eval_imgs; excludes training/data raster trees outside these roots. Category is a path-based navigation hint, not a quality judgment.",
        "dimensions_note": "Raster dimensions are pixel width/height from the original file header. SVG dimensions are null; svg_viewport preserves declared width/height/viewBox without rasterizing.",
        "bytes_total": sum(row["bytes"] for row in rows), "formats": dict(Counter(row["extension"] for row in rows)),
        "files": rows}, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return len(rows), sum(row["bytes"] for row in rows)

def main():
    documents = sorted(
        path for path in ROOT.rglob("*")
        if path.is_file() and path.suffix.lower() in EXTENSIONS
        and not EXCLUDED_PARTS.intersection(path.parts)
    )
    with OUTPUT.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(("path", "format", "category", "normalized_entry", "disposition", "sha256", "exact_duplicate_paths", "reason"))
        digests = {path: sha256(path) for path in documents}
        hashes = {}
        for path in documents:
            digest = digests[path]
            hashes.setdefault(digest, []).append(path)
        for path in documents:
            category, reason = classify(path)
            digest = digests[path]
            duplicates = [item.relative_to(ROOT).as_posix() for item in hashes[digest] if item != path]
            if duplicates:
                category = "D exact duplicate document"
                reason = "Byte-identical to these retained paths: " + "; ".join(duplicates) + ". Semantic role/reference review is still required; preserve original paths."
            target = current_target(path, category)
            writer.writerow((
                path.relative_to(ROOT).as_posix(), path.suffix.lower().lstrip("."), category,
                target, "retained in place", digest, "; ".join(duplicates),
                reason + " No file was moved or deleted in this documentation pass.",
            ))
    image_count, image_bytes = build_image_inventory()
    print(f"cataloged {len(documents)} documents and {image_count} in-scope image-evidence files ({image_bytes} bytes)")


if __name__ == "__main__":
    main()
