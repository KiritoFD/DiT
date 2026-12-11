"""Index dedicated documentation figures and verify original copied pixels."""

import hashlib
import json
from pathlib import Path

from PIL import Image

from build_huizong_examples import main as build_huizong

ROOT = Path(__file__).resolve().parents[4]
FIGURES = ROOT / "docs/method/figures"
COPIES = {
    **{f"matrix64/{arm}_poster.png": f"ANALYSIS/style_repr_injection_matrix_20261026/progress_posters_20261028/{arm}.png"
       for arm in ("S0", "S4", "J0", "J2")},
    "top8/binary_test200.png": "docs/method/figures/top8/binary_test200.png",
    "top8/historical_test200.png": "docs/method/figures/top8/historical_test200.png",
    "top8/support_sampling_tradeoff.png": "docs/1201/coverage_and_tradeoffs.png",
    "top8/training_samples.png": "docs/method/figures/top8/training_samples.png",
    "top8/sharp_partial_common_20.png": "docs/125/assets/sharp4_partial/sharp_partial_common_20.png",
    "huizong/training_9.png": "docs/125/assets/sharp4_partial/sharp_partial_huizong_train9.png",
    "huizong/eval_9.png": "docs/125/assets/sharp4_partial/sharp_partial_huizong_kai9.png",
    "huizong/Qwen_topology_close_top30.png": "docs/125/assets/qwen21_topology_full/poster_top30.png",
    "huizong/area_match_screen10.png": "docs/125/assets/hz_qwen_stroke_align_screen/poster.png",
}


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    build_huizong()
    rows = []
    for path in sorted(FIGURES.rglob("*.png")):
        name = path.relative_to(FIGURES).as_posix()
        with Image.open(path) as image:
            width, height = image.size
        row = {"file": name, "bytes": path.stat().st_size, "width": width,
               "height": height, "sha256": sha256(path)}
        if name in COPIES:
            source = ROOT / COPIES[name]
            if sha256(source) != row["sha256"]:
                raise ValueError(f"Copied figure differs from source: {name}")
            row.update(kind="byte-identical copy", source=COPIES[name])
        else:
            provenance = path.with_suffix(".json")
            record = json.loads(provenance.read_text(encoding="utf-8"))
            if record["poster"]["sha256"] != row["sha256"]:
                raise ValueError(f"Contact sheet provenance mismatch: {name}")
            row.update(kind="contact sheet", source=provenance.relative_to(ROOT).as_posix())
        rows.append(row)
    if len({row["sha256"] for row in rows}) != len(rows):
        raise ValueError("Duplicate figure content; keep one canonical gallery entry")
    (FIGURES / "catalog.json").write_text(json.dumps(rows, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"cataloged {len(rows)} SHA-unique method figures")


if __name__ == "__main__":
    main()
