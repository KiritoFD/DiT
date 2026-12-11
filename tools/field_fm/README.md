# Field-FM F0/F1

This directory provides the Sprint 4 time-boxed baseline and five-channel arm.
Both arms train a compact 128x128 flow-matching U-Net from the Sprint 1 int8
geometry memmap. `f0` reads only `I`; `f1` reads `[I, S, U_tilde, V_tilde, D]`.

The metadata contract is the builder output: `shape=[N,5,128,128]`, int8 raw
memmap, per-channel `scale` and `zero_point`, and a boolean `valid_bitmap.npy`.
Relative paths are resolved against the metadata file, so a cache can be moved
as one directory. Invalid rows are excluded before the DataLoader starts.

Run a production arm with:

```powershell
python -m tools.field_fm.train --config tools/field_fm/f1_config.json
```

The loss uses pixel weighting `1 + 4*S` for F1. For `t < 0.3`, it adds an
orientation background penalty and an SDF sign penalty. F0 uses ordinary MSE and
has no geometry regularizer. Checkpoints are atomically replaced at the configured
interval. The smoke command creates a tiny real int8 memmap and executes one CUDA
step for each arm:

```powershell
python -m tools.field_fm.smoke
```

No long run is included in the smoke check; quality and the 10K-step Go/No-Go
decision require the real cache and fixed evaluation panel.
