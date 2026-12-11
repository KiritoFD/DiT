# Tolerant skeleton diagnostics

Run after the parent, control and foreground treatment have completed the same
official3090 EMA/Heun50/CFG1 eval200 protocol:

```powershell
python -m tools.posttrain_1203.analysis.tolerant_skeleton `
  --parent <posttrain_1203/eval_100k> `
  --control <control-run/gpu_eval_103k> `
  --treatment <foreground-run/gpu_eval_103k> `
  --train-csv <assets/flux-full/train_weighted_50k.csv> `
  --out <posttrain_1203/tolerant_skeleton.json>
```

The script reads existing `g{idx}.png`/`gt{idx}.png` only; it never loads a
model, uses a GPU, or writes into the official metric CSV. It validates each
`complete.json`, source CSV/noise protocol, sample index and labels, then checks
that paired GT PNGs are pixel-identical. Images must be256×256, RGB/L input is
converted to grayscale, and foreground is exactly `mean(gray/255)<0.5` (black
ink on white background), matching `src.eval.metrics.skel_iou`.

Each binary skeleton is produced by the existing `src.eval.metrics._skeletonize`.
Tolerance F1 counts a skeleton pixel as matched when the nearest opposite
skeleton point is at Euclidean distance≤2 or≤4 pixels; precision/recall are
combined harmonically. Symmetric Chamfer is the mean of the two directional
nearest-skeleton distances in image pixels; both raw and tolerance-capped
Chamfer are reported at2px and4px thresholds. There is no registration or image
shift. If both skeletons are empty, F1=1 and Chamfer=0; this identifies GT that
was already blank. If only one is empty, F1=0 and raw Chamfer is the 256px image
diagonal, penalizing a blank prediction against an inked target. Both-empty
and one-empty cases are exposed in JSON and per-image CSV. Per-image CSV, arm
means, treatment−control character-cluster bootstrap CIs and exact-cell support
strata 0/1–4/5+ are saved to adjacent CSV/JSON; zero support is further split
into trained versus untrained writer/script slots.

These are supplementary structural diagnostics. They do not establish writer
style, character recognition or independent-test generalization. Strict
skeleton IoU remains in the official CSV as a distinct measure.


# Full-clean source-chain audit (CPU only)

The fixed36-row audit follows 9 writer/script slots×2 entries, then separate same-condition
training rows for 乘/冠 (3 each; these are different images from the held-out eval GT),
four historical `is_inverted=1` candidates, works-metadata strata, and ink-ratio/width
extremes. The order is deterministic by training CSV and sort key, not randomized. It
saves four contact sheets and structured metadata without altering any input. A filled
sampling target means only that a row with that metadata was selected; it is not a
model-driven quality finding. A `review_flags`/`reject_reasons`/author-reassignment category with no rows
is recorded as unavailable rather than fabricated. Historical inversion flags cue manual
review only; they do not prove the current saved image's visual polarity.

```bash
python -m tools.posttrain_1203.analysis.source_audit \
  --train-csv assets/flux-full/train_weighted_50k.csv \
  --project-root /root/Workspace/DiT \
  --font tools/fonts/SimHei.ttf \
  --out assets/flux-full/posttrain_1203/source_audit
```

Paths `source_image_path` and `selected_source` may refer to earlier binary/cleaned
outputs rather than earliest scans. For hard cases the selected training rows are different
images with the same writer/script/character, not the eval GT itself. Text labels and image
polarity must be judged separately.


# Literal Unicode OCR audit (CPU only)

Use this triage on a **preselected, immutable manifest**, not to let OCR choose or delete training rows. It reads current target, raw grayscale source and/or selected-source stage for each ID; empty optional paths are skipped. It rejects cursive rows, missing required identities, broken files, foreign output manifests and altered journal identities. Literal OCR text, CSV label, stage, view and confidence stay separate. No OpenCC, relabeling, filtering, or image/latent hashing occurs. Compact PP-OCR exposes CTC ids and frame scores only, so the script reports an emitted-character mean score, not top2 probability or a calibrated confidence interval. Predictions are a review queue; even high-confidence disagreement does not prove the CSV or glyph is wrong.

Protocol: CPUExecutionProvider only, ORT intra-op threads configurable (default4), inference batch is OCR views (default8). For each image/stage it makes two views: autocontrast grayscale with border-based polarity normalization, and Otsu binary from that view. Both use the historic BGR/aspect-resize-to-height48/max-width320/zero-padding/[-1,1] input contract. Literal comparison preserves Unicode codepoints; the OCR vocab includes 託/托 and 務/务 separately. Existing secondary filtering applied OpenCC T2S before label comparison; that normalization must never be implicit here. Cursive is rejected because historical policy excludes cursive OCR.

The runner resumes by `(img_id,stage,view)` after checking output protocol, manifest hash and every existing row's image path/stage/view/category/label identity. It flushes each batch and writes measured rate and ETA in `status.json`. The model contract is asserted: one dynamic float input shaped `N×3×48×W`, compact CTC index/score outputs with the expected names, and a character metadata vocabulary. It stores model path and size but does not hash model or images.

Example using a 144-row manifest exported from the current full training CSV and accessible current/raw/selected PNG paths:

```powershell
python tools/posttrain_1203/analysis/literal_ocr.py `
  --manifest assets/flux-full/posttrain_1203/literal_ocr_144.json `
  --model data/top8_label_clean/pp_compact.onnx `
  --out assets/flux-full/posttrain_1203/literal_ocr_144 `
  --batch 8 --threads 4
```

A 5-row CPU smoke manifest and outputs live under ignored `assets/posttrain_1203/literal_ocr_smoke*`; the manifest covers two raw/current candidates and three historical Klein examples, not a random training subset. It produced24 predictions (5 rows×available image stages×2 views) and resumed idempotently. A foreign manifest was refused. The actual current target for381561 OCRs as 案 (.57/.52), and404857 as 象/眾 (.20/.22); their raw grayscale sources OCR as 託 (.986/.998) and 務 (.999/.999). These are **low-confidence target disagreement signals**, not proof the full-clean generation is incorrect. The OCR model/contract is compact and context-free; compare the PNG visually and keep the raw literal label policy separate.


Actual frozen pilot results are archived locally at `assets/posttrain_1203/literal_ocr_pilot_144/` with immutable manifest, protocol, summary and per-stage CSV. It ran on the3090 host using CPUExecutionProvider only:144 rows,720 views,757.6s,0.95 views/s. The11-minute elapsed run did not use the GPU. Summary: target-gray literal agreement105/144, disagreement18, low-confidence review21; the14-row low-input-ink enriched tail yielded no exact high-confidence target OCR matches. This is a review triage sample, not a full-data error-rate estimate or label authority. The actual 28-case candidate sheet is `assets/posttrain_1203/literal_ocr_candidates.png`; high-confidence differences need manual review against raw source and stage.
