# Frozen polarity sensitivity sidecar

This is an exploratory CPU-only sensitivity analysis of already saved 3090 evaluation PNGs. It never edits official metrics, GT images, predictions, or training data. The caller must provide a frozen JSON annotation covering all 200 source rows. Only the reviewed `img_id=204638` row (`乘`) may use `invert_gt`; all others must be `identity`. The script rejects missing, duplicated, reordered, relabeled, or unauthorized annotations and requires the explicit `--csv` file bytes to match each official completion identity.

Example invocation (paths are explicit and relocatable):

```powershell
python tools/posttrain_1203/analysis/polarity_sidecar.py `
  --parent <eval_100k> --control <control_gpu_eval_103k> `
  --treatment <foreground_gpu_eval_103k> --csv <eval_test200.csv> `
  --annotations <reviewed_frozen_200_rows.json> --out <new_sidecar.json>
```

The JSON and adjacent CSV are new artifacts. Metrics are recomputed from RGB channel means at threshold 0.5; predictions remain untouched. The sidecar reports raw and annotation-frozen GT polarity variants for ink IoU, soft ink ratio and absolute deviation from one, official Gaussian-window SSIM, strict skeleton IoU, tolerance skeleton F1 at 2/4 px, and symmetric Chamfer. Original LPIPS is copied from the validated official scalar CSV and is explicitly not recomputed under the alternate GT. Bootstrap intervals use 5,000 paired character-cluster draws.

An inversion of one reviewed scan is a sensitivity analysis, not a new independent test, a canonicalization rule, or grounds to replace the original GT. It does not by itself settle the training data's polarity conventions or reverse other treatment regressions.
