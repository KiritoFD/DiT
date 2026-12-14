"""Audit saved GT, char/script labels, STD, and optional OpenCC variants."""
import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

from tools.geometry_memmap.fields import build_fields, fields_to_attrs, ATTR_NAMES
from tools.pred_bias.binary.build import ROOT


def read_index(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return {(row["script_id"], row["character"]): row
                for row in csv.DictReader(stream)}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--max-per-char", type=int, default=2)
    parser.add_argument("--opencc", action="store_true")
    args = parser.parse_args()
    config = json.loads((Path("tools/pred_bias/binary/train/s4.json")).read_text())
    root = Path(config["data_csv"]).resolve().parent
    std_root = Path(config["std_soft_root"])
    index = read_index(std_root / "index.csv")
    remap = json.loads(Path(config["char_remap_json"]).read_text())
    aliases = {}
    with open("data_audit/manifests/master.csv", encoding="utf-8-sig", newline="") as stream:
        master = csv.DictReader(stream)
        for i, row in enumerate(master):
            aliases[i] = set(json.loads(row["jdj_chars_json"])) if row["jdj_chars_json"] else set()
    converter = None
    if args.opencc:
        from opencc import OpenCC
        converter = OpenCC("s2t").convert
    counters = Counter()
    diagnostics = defaultdict(lambda: defaultdict(list))
    chosen = defaultdict(int)
    rows = []
    with (root / "train_corrected.csv").open(encoding="utf-8-sig", newline="") as stream:
        for row_id, row in enumerate(csv.DictReader(stream)):
            key = (row["script_id"], row["character"])
            if key not in index:
                counters["missing_std"] += 1
            else:
                counters["has_std"] += 1
            if row["character_id"] not in remap:
                counters["missing_char_id"] += 1
            if row_id in aliases:
                if aliases[row_id] and row["character"] in aliases[row_id]:
                    counters["alias_match"] += 1
                elif not aliases[row_id]:
                    counters["alias_blank"] += 1
                else:
                    counters["alias_conflict"] += 1
            if converter and converter(row["character"]) != row["character"]:
                counters["opencc_s2t_changes"] += 1
                counters["opencc_requires_review"] += 1
            if chosen[key] < args.max_per_char:
                image_path = Path(row["image_path"])
                with Image.open(image_path) as image:
                    image = image.convert("L")
                    ink = np.asarray(image) == 0
                gt_fields, reason, _ = build_fields((~ink).astype(np.float32))
                if reason:
                    counters["gt_geometry_reject"] += 1
                else:
                    gt_attrs = fields_to_attrs(gt_fields)
                    std_meta = index[key]
                    std_path = std_root / std_meta["path"]
                    with Image.open(std_path) as std_im:
                        std = np.asarray(ImageOps.invert(std_im.convert("L")), dtype=np.float32) / 255
                    std_fields, std_reason, _ = build_fields(1-std)
                    if std_reason:
                        counters["std_geometry_reject"] += 1
                    else:
                        std_attrs = fields_to_attrs(std_fields)
                        record = dict(img_id=row["img_id"], row_id=row_id,
                                      script_id=row["script_id"], script=row["script"],
                                      character=row["character"], writer=row["calligrapher"],
                                      source=row["source"], dataset_group=row["dataset_group"],
                                      alias="|".join(sorted(aliases[row_id])),
                                      alias_match=row["character"] in aliases[row_id],
                                      std_key=std_meta["codepoint"], std_font=std_meta["font_file"],
                                      gt_path=row["image_path"], std_path=str(std_path),
                                      gray_mae=float(np.abs((~ink).astype(np.float32)-std).mean()),
                                      geometry_l2=float(np.linalg.norm(gt_attrs-std_attrs)),
                                      ink_gt=float(ink.mean()), ink_std=float((std>0.5).mean()),
                                      aliases=list(sorted(aliases[row_id])))
                        diagnostics[key[1]][key[0]].append(record)
                        rows.append(record)
                chosen[key] += 1
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8", newline="") as stream:
        fields = list(rows[0])
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({**row, "aliases": json.dumps(row["aliases"], ensure_ascii=False)})
    summary = dict(rows=124486, std_keys=len(index), remap_classes=len(remap),
                   checked_images=len(rows), max_per_glyph=args.max_per_char,
                   counters=dict(counters), geometry_dims=list(ATTR_NAMES),
                   s2t_policy="candidate only; never rewrites GT or STD key automatically",
                   examples={char: {script: values[:3] for script, values in by_script.items()}
                             for char, by_script in sorted(diagnostics.items())})
    summary_path = args.output.with_suffix(".json")
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"rows": len(rows), "counters": dict(counters), "summary": str(summary_path)},
                     ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
