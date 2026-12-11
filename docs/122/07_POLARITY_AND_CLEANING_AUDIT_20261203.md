# GT polarity and OCR cleaning audit · 2026-12-03

This document replaces earlier mistaken claims that the difficult **乘** output was near blank or that Klein introduced the 託/托 radical difference. New evidence and the frozen CPU audit narrow those conclusions.

## Frozen GT polarity sensitivity for 乘

The eval200 target `img204638` (`idx=19`, 欧阳询/楷/乘) is a white glyph on a black rubbing background. The evaluator compares raw RGB threshold masks with a black-ink-on-white assumption. A frozen sidecar inverted only that one row for sensitivity; original GT, images, and official scalar CSVs were untouched. It changed this individual control Ink-IoU from `.0591` to `.3536` and alpha2 from `.0697` to `.3878`. Therefore the raw metric does **not** justify describing 乘 as near blank. This one-row sensitivity does not set a global GT rule or alter the arm comparison: alpha2 still has panel SSIM/LPIPS regression and mean soft-ink about1.321.

| Panel metric | Control103k raw | Alpha2 103k raw | Treatment−control raw | Same contrast after one-row frozen polarity sensitivity |
|---|---:|---:|---:|---:|
| Ink-IoU | .25264 | .29926 | +.04662 | +.04674 |
| SSIM | .52474 | .48482 | −.03992 | −.03992 |
| Soft-ink ratio | .89855 | 1.32096 | +.42241 | +.42279 |
| LPIPS, retained from raw official CSV | .4337 | .4508 | +.0171 | +.0171, not recomputed |

Raw and sensitivity records: `assets/posttrain_1203/gt_polarity_sidecar_reviewed204638.json/.csv`; frozen annotation: `assets/posttrain_1203/gt_polarity_annotations_frozen.json`. The development eval200 panel was reused and is not independent.

## Source-codepoint mismatch: 託/托 and 務/务

The original grayscale scans for `img381561` and `img404857` were found in `data/selection_8writers/imgs/`. They visibly show 託 and 務. The source-selection manifest and current training CSV use simplified literals 托 and 务. PP-OCRv5 compact on CPU corroborates raw scans (託 `.98555`, 務 `.99871`). A prior secondary OCR workflow explicitly ran OpenCC T2S before comparing results, converting 託→托 and 務→务; that agreement is not evidence of literal codepoint agreement.

The early V4 binary image of381561 is unreadable to OCR (記, `.28968`), because weak radical strokes disappeared; the raw scan still shows 託. This is a source-label normalization convention, not evidence that Klein changed the radical. For404857, the current full-clean target is too ambiguous for this OCR model; do not infer its identity from this pilot. These rows illustrate that input OCR, selected intermediate, generated clean candidate and final training target are distinct stages. A candidate from another Klein run must not be conflated with the current full-clean inference provenance.

The dataset must explicitly state whether its label contract is literal Unicode or canonical simplified labels. Future cleaning reviews must keep raw OCR literal, CSV literal and any explicitly authorized normalized codepoint in separate columns. Never silently apply OpenCC to decide identity, and never automatically replace or delete rows based on OCR disagreement.

Evidence paths: `assets/posttrain_1203/source_label_normalization_panel.png` shows raw scan/V4 binary/historical candidate/current target for both IDs. `assets/klein_quality256_capacity/metadata/{381561,404857}.json` documents an earlier candidate cohort. Full-clean journal for the current inference was not recovered, so these historical candidates do not identify that exact generation event.

## Frozen 144-row non-cursive literal OCR pilot

The pilot sampled eight training writer/script slots, balanced `flux` and `new` where both were available, added the two normalization cases, and then sampled low-stored-input-ink metadata. It explicitly excluded 草书. The immutable manifest binds each row to the current target PNG plus original grayscale and selected-source paths when available. No training images, labels, cache, or split were changed.

PP-OCRv5 compact ran on the3090 host with `CPUExecutionProvider` only (`CUDA_VISIBLE_DEVICES` empty), four CPU threads, two views per source image (border-normalized grayscale and Otsu), and literal Unicode decoding. The remote run took757.6s for720 image-view tasks, about.95 views/s; this is pilot throughput, not full-dataset ETA. The summary’s `<.5` confidence threshold only marks `review`; confidence is not calibrated. OCR text is a triage signal, not semantic ground truth.

| Image stage / stratum | Agreement | Literal disagreement | Low-confidence review | n |
|---|---:|---:|---:|---:|
| Target / balanced both-cohort slots | 91 | 10 | 11 |112|
| Target / available-only slots |14|1|1|16|
| Target / source-label normalization cases |0|1|1|2|
| Target / lowest-input-ink tail |0|6|8|14|
| Raw source / balanced both-cohort slots, gray view |42|6|8|56|
| Selected source / balanced both-cohort slots, gray view |93|7|12|112|

Across all144 target gray views,105 were literal agreements,18 disagreements and21 low-confidence reviews. One example, ID381561, has original OCR 託 vs CSV 托; the current clean target is OCR 案 at.571/.522 across views. ID404857 raw OCR is 務 while CSV is务, selected source OCR is punctuation, and target OCR (`象`/`眾`, about.2 confidence) is review-only. These results show a real stage/target discrepancy worth manual inspection, but OCR cannot establish what glyph should be on the document. Do not change labels or remove targets from this pilot alone. In the 14 low-input samples, target OCR found no high-confidence exact agreement; this is an intentionally enriched tail sample, not an error-rate estimate. Handwriting, cropping and model confusion all affect recognition.

Pilot artifacts: `assets/posttrain_1203/literal_ocr_pilot_144/manifest.json`, `results/predictions.csv`, `results/summary.json`, and `results/protocol.json`. The resumable CPU-only tool is `tools/posttrain_1203/analysis/literal_ocr.py`; it rejects cursive rows and never normalizes labels or modifies images.

## Data and training decision

No full-clean data or current training manifest has been modified. This pilot is too small and OCR confidence too weak to call the clean set corrupt or train against OCR pseudo-labels. The first follow-up is a manual source review of the18 high-confidence literal disagreements and the low-ink review group, retaining original grayscale and current target side-by-side. The manifest does not provide original-work identifiers for all rows; unresolved cases should remain unresolved.

The alpha2/alpha0.5 FM foreground-weighting arms are both non-accepted development results. The alpha0.5 matched panel improves Ink-IoU but worsens SSIM and LPIPS beyond the preset guard. There is no reason to repeat a strength sweep. If an objective change is reconsidered, first run the proposed fixed-batch decoder-gradient diagnostic using the correct Top8 VAE contract; do not launch another training arm until that diagnosis is reviewed. The eval200 panel is not an independent test; any selected candidate still needs a frozen source/character holdout and another training seed.


### 2026-12-03 22:58 CST · fixed28 provenance limit

Visual review of the frozen28-candidate sheet does not resolve the source identity question. Twenty-two original grayscale inputs are retained, six `new` rows have no raw input, the full-clean inference journal was not recovered, and selection metadata lacks original-work/catalogue identifiers. Cases such as raw异 versus target核 or raw垂 versus target交 establish a stage change only; OCR is triage and cannot determine intended text. The literal-Unicode versus canonical-simplified training-label contract remains undecided. No data or labels were changed.
