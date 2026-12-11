# Fixed matched poster

This poster requires all three matching GPU evaluations (parent/control/treatment). `--treatment-label` can label a dose arm (e.g. `fg α.5`).
The user resumed the paired experiment on2026-12-03; actual completion is tracked
by the parent agent and remote completion files. Preparing this tool is not
evidence that the training endpoints or real matched poster are complete.

```powershell
python tools/posttrain_1203/report/poster.py `
  --parent <eval_100k> `
  --control <control/gpu_eval_103k> `
  --treatment <foreground/gpu_eval_103k> `
  --history-config tools/posttrain_1203/report/history_config.json `
  --v4-evolution assets/v4_evolution_poster_20261128/manifest.json `
  --v4-step 40000 `
  --out assets/posttrain_1203_comparison.png
```

Each directory must contain the official `complete.json`,
`eval_stdskel_batch.csv`, and
`eval_samples_ctrl/step0100000/eval200fix/{g,gt}<idx>.png` (103000 for the arms).
The complete panel identities are checked; the displayed GT pixels must agree
across all three arms. Image files are resolved from their own explicit CSV
indices, never from directory ordering. No hashes are computed.

Selection uses no model metrics: two distinct characters per available
training writer/script slot, with fixed “乘” (`img204638`, idx19) and “冠”
(`img404903`, idx191), then lowest-index additions from least-represented
slots until 20 different characters are selected. **The existing eval200 has
zero 王羲之·行 samples, so it can cover only eight of the nine training slots.**
The image header and provenance explicitly list this missing slot; available
王羲之·草 examples must not be relabeled as 行. Covering the ninth slot requires
additional matched evaluation images, which this rendering tool never generates.
The eval200 source also includes combinations outside the training slots; those
are intentionally not represented here. Eval200 remains a reused diagnostic
panel, not independent test evidence.

Optional historical columns are explicit and may have different protocols.
`--history-config history.json` can add the V5 archive by fixed image ID; rows
absent from its manifest are visibly labelled `未存档`:

```json
[
  {
    "label": "V5 archived",
    "directory": "../history/v5",
    "manifest": "../history/manifest.json",
    "pattern": "v5_{idx}.png"
  }
]
```

A history manifest is either a CSV with `idx,img_id,char,calligrapher,script`,
or JSON with `samples` entries containing
`index,img_id,character,calligrapher,script`. Extra fields are ignored. Match is
by image ID and all labels; the historical index can differ. Patterns may use
`{idx}` or `{img_id}`. When a selected sample is absent from an explicitly
requested historical manifest, its tile says **未存档**, the JSON image path is
null, and `unavailable_sources[label]` records the reason and manifest. The CSV
also has an explicit unavailable-reason column. If the historical manifest has
the sample but its PNG is missing, the tool raises rather than disguising the
broken asset as an unarchived sample. Conflicting labels likewise raise.
The archived V5 manifest covers8/20 fixed panel samples; `冠` is not
included. Its checkpoint step is not established, so its label does not assert
60k. The fixed V4 evolution manifest has real10k/20k/30k/40k PNGs; pass
`--v4-evolution assets/v4_evolution_poster_20261128/manifest.json` and
`--v4-step 40000` (or10000/20000/30000) to show the matching historical samples.
The archived fixed20 test selection overlaps eight rows with the current20-row poster. The correctly remapped V4 40k images and V5 archived images are rendered from a small manifest-matched local bundle; each column has8 real images, and12 absent rows (including冠) are explicitly marked unavailable. These historical rows use earlier data/protocols and are descriptive, not independent validation of the expanded dataset. Omit history flags to record `history_provided: false`; no placeholder
history column is drawn.

Outputs are the PNG, same-name CSV with sample identities and all source paths,
and JSON with protocols/selection/provenance. Images are displayed without
cropping, alignment, thresholding, or stroke corrections. The bundled SimHei
font is the default; `--font` can select another Chinese-capable TTF/TTC.

Use`--synthetic` for every synthetic layout fixture. It adds a large red
**SYNTHETIC / LAYOUT TEST** banner at the top and records
`synthetic_layout_test: true` in JSON. Never present these layout outputs as
model generations. Omit this flag for verified actual evaluation outputs.
