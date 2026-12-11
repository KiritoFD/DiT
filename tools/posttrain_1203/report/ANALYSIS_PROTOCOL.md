# Foreground-FM endpoint analysis contract

Declared on 2026-12-03 while the matched control arm was still training, before
the 103k treatment endpoint was available. This is an engineering screen on
the reused eval200 diagnostic panel, not independent test validation.

## Inputs and pairing

`compare.py` keeps the existing queue CLI and adds optional `--train-csv` for
local replication. Each of parent/control/treatment must point to the official
`eval_stdskel_batch.csv` next to a successful `complete.json`. It requires 200
unique image IDs and contiguous unique indices, parent step 100000, arm steps
103000, 3090 GPU, EMA, Heun50, CFG1 and batch16. The source CSV digest, official
fixed-noise protocol, image ID, index, character, writer, script, evaluation set
and GT mass/hole measurements must match. Only small CSV content is hashed;
the tool does not hash images, latent caches or checkpoints.

All contrasts are right minus left: control-parent, treatment-control and
treatment-parent. For each contrast, 5000 seeded character-cluster bootstrap
draws resample whole characters with replacement across all their writer/
script rows. The estimand remains the sample-weighted panel mean, not a mean
that gives every character equal weight. The same resamples serve all metrics.

Training support counts exact `(writer, script, character)` rows in the actual
training CSV. Zero, 1-4 and 5+ groups each receive means and paired intervals.
Hard cases list all matching 欧阳询/楷/乘 and 冠 rows with image ID and index,
avoiding the old possibility of overwriting multiple same-character cases.
The original support strata are preserved, but zero support does not by itself
mean an unseen character inside a trained writer/script slot. `slot_groups`
and `slot_contrasts` therefore additionally split `supported_slot` and
`unsupported_slot` across the full panel and inside the zero-support subset
(`zero_supported_slot` / `zero_unsupported_slot`), with actual counts, means
and paired intervals. `protocol.slot_coverage` records each union slot's train
row count and eval row count, including trained slots absent from this panel.
The support counts and coverage are computed from the supplied training CSV;
no historical 80/61/59 or 9-slot total is hardcoded.

## Metric meanings

- Near-blank is `soft_ink_ratio < 0.10`: generated soft ink mass relative to the
  same GT, as in the official in-memory evaluator. It is not an absolute white
  pixel threshold. It is reconstructed from rounded CSV ratios; a value within
  the CSV rounding precision of .10 can differ from the unrounded summary.
- `ink_abs_error` is per-image `abs(soft_ink_ratio - 1)`, averaged afterward.
  This detects both over-inking and under-inking without cancellation.
- `frag_abs_error` is per-image `abs(frag_ratio - 1)`. Fewer components alone
  is not success: erased strokes and merged components can reduce that ratio.
- `hole_abs_error` is per-image `abs(hole_pred - hole_gt)`. This is enclosed
  white area, not a complete measure of missing strokes or open gaps.
- Skeleton IoU is strict pixel overlap after skeletonization. Tolerant
  skeleton F1/Chamfer cannot be reconstructed from these scalar CSV columns
  and is explicitly reported missing rather than invented.

## Candidate screen

The primary contrast is treatment-control Ink-IoU: its 95% paired lower bound
must exceed zero. Additionally, the adverse-side 95% bound must stay within
these predeclared absolute engineering margins:

| Secondary safeguard | Adverse change | Allowed margin |
|---|---|---:|
| LPIPS | increase | .005 |
| Strict skeleton IoU | decrease | .001 |
| Near-blank rate | increase | .01 |
| Ink absolute error | increase | .05 |
| Component ratio absolute error | increase | .10 |
| Hole absolute error | increase | .01 |

`decision.status=improved` means only that this candidate screen passed.
`regressed` means primary Ink-IoU's upper bound is below zero or a safeguard's
whole interval exceeds its adverse margin; other cases are `inconclusive`.
These margins are explicit engineering tolerances, not validated perceptual
equivalence bounds. Intervals besides the primary are descriptive and no
multiple-comparison correction is asserted. Every outcome keeps
`accepted_model=false`: GT/history image review, independent style/character
validation and another training seed remain necessary for robust acceptance.

## Local checks completed

A synthetic 200-row CLI fixture passed with UTF-8 BOM and reversed CSV file
order while preserving semantic indices; all three support strata, both hard
cases and all three contrasts were present. Mismatched index, character,
script, writer, GT mass and GT holes were rejected, as were nonfinite metrics
and a CPU completion identity. A known unequal-cluster fixture (three A rows
with zero delta and one B row with delta 1) produced sample mean .25 and
interval [0, 1]. Repeatability, an unchanged/inconclusive control, a valid
candidate and rejection of extra-ink damage were checked. Python compilation
and targeted diff whitespace checks passed. No remote or GPU was used.

A second synthetic fixture added 40/200 examples from an untrained writer/
script slot plus one training-only slot. The report recovered 160 trained-slot
and 40 untrained-slot examples, split 94 zero-support examples into 54 inside
trained slots and 40 outside, and retained the training-only slot with zero
evaluation coverage. These are fixture counts, not actual experiment results.
