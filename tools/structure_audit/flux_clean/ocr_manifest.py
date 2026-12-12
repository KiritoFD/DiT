"""Build immutable, row-aligned OCR triage manifest for RAW/Flux pairs."""
import csv
import hashlib
import json
from pathlib import Path


def main():
    rows = list(csv.DictReader(Path("runs/pred_bias_1212/raw_binary_v2/train_corrected.csv").open(
        encoding="utf-8-sig", newline="")))
    master = list(csv.DictReader(Path("data_audit/manifests/master.csv").open(
        encoding="utf-8-sig", newline="")))
    assert len(rows) == len(master) == 124486
    records = []
    for row_id, (train, source) in enumerate(zip(rows, master, strict=True)):
        assert train["img_id"] == source["img_id"]
        records.append(dict(img_id=train["img_id"], row_id=row_id,
            target_path=train["image_path"], raw_path=source["raw_scan_path"],
            selected_source=source["cleaned_path"], character=train["character"],
            script=train["script"], calligrapher=train["calligrapher"],
            slot_name=train["slot_name"], dataset_group=train["dataset_group"],
            source_aliases=json.loads(source["jdj_chars_json"]) if source["jdj_chars_json"] else [],
            multi_char=source["jdj_multi_char"], category="full_train_v2"))
    output=Path("runs/pred_bias_1212/flux_clean/ocr_manifest.json")
    output.parent.mkdir(parents=True,exist_ok=True)
    payload=dict(version=1,rows=records)
    output.write_text(json.dumps(payload,ensure_ascii=False,separators=(",",":")),encoding="utf-8")
    print(json.dumps(dict(rows=len(records),sha256=hashlib.sha256(output.read_bytes()).hexdigest(),
                          raw=sum(bool(r["raw_path"]) for r in records),
                          flux=sum(bool(r["target_path"]) for r in records)),ensure_ascii=False))


if __name__ == "__main__": main()
