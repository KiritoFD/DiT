"""Route uncertain crops away from the training CSV, preserving every source."""

from collections import Counter
import csv
import json
from .export import BASE, OUT


def decide(m, char):
    reject, review = [], []
    if float(m["removed"]) > 0.20 or float(m["iou"]) < 0.55:
        reject.append("large_change")
    if int(m["tiny"]) >= 12 or float(m["fragments"]) > 0.04:
        reject.append("heavy_debris")
    if float(m["polarity_confidence"]) < 0.2:
        reject.append("polarity")
    if float(m["removed"]) > 0.10 or float(m["iou"]) < 0.88:
        review.append("stroke_risk")
    if int(m["tiny"]) >= 5 or float(m["fragments"]) > 0.012 or int(m["cc"]) >= 17:
        review.append("fragments")
    if (float(m["rough"]) > 30 and int(m["grain"])) or float(m["retained"]) < 0.90:
        review.append("texture")
    if int(m["grain"]) and float(m["raw_ink"]) > 0.31:
        review.append("dense_grain")
    if char in "一二三八十" and int(m["cc"]) > {"一": 1, "二": 2, "三": 3, "八": 2, "十": 1}[char]:
        review.append("extra_marks")
    return ("reject" if reject else "review" if review else "keep"), "|".join(reject + review)


if __name__ == "__main__":
    source = BASE / "raw_binary_v3"
    rows = list(csv.DictReader((source / "train_corrected.csv").open()))
    audit = list(csv.DictReader((OUT / "audit.csv").open()))
    assert len(rows) == len(audit) == 124486
    kept, excluded = [], []
    counts = Counter()
    slots = {}
    for r, m in zip(rows, audit, strict=True):
        assert r["img_id"] == m["img_id"]
        status, reason = decide(m, r["character"])
        m.update(status=status, reason=reason, slot=r["slot_name"], character=r["character"])
        counts[status] += 1
        slots.setdefault(r["slot_name"], Counter())[status] += 1
        if status == "keep":
            kept.append(dict(r, image_path=m["image_path"], ink_ratio=m["ink_ratio"], processing="denoised_v1"))
        else:
            excluded.append(m)
    for r in kept:
        r["sample_weight"] = 1 / len(kept)
    for name, records in [("train.csv", kept), ("excluded.csv", excluded), ("quality.csv", audit)]:
        with (OUT / name).open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(records[0]))
            writer.writeheader()
            writer.writerows(records)
    lost = {r["character"] for r in rows} - {r["character"] for r in kept}
    report = dict(
        counts=counts,
        slots=slots,
        lost_chars=sorted(lost),
        changed_kept=sum(m["status"] == "keep" and float(m["iou"]) < 1 for m in audit),
    )
    (OUT / "summary.json").write_text(json.dumps(report, ensure_ascii=False, indent=2))
    print(counts, slots, len(lost), report["changed_kept"])
