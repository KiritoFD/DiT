# Matched checkpoint distribution diagnostics

Run on ssh `3090`, in `/root/Workspace/DiT`, with the existing `s4_cpu_eval`
environment and cached Inception weights. These scripts are diagnostics, not an
independent final benchmark.

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
 /root/miniconda3/envs/s4_cpu_eval/bin/python tools/fid_compare/checks.py
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
 /root/miniconda3/envs/s4_cpu_eval/bin/python tools/fid_compare/run.py
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
 /root/miniconda3/envs/s4_cpu_eval/bin/python tools/fid_compare/kid_check.py
```

`run.py` uses identical per-image CPU EMA samples, one fixed GT reference and
CleanFID 2048-dimensional Inception features. Its low-rank FID calculation is an
algebraic computation of empirical FID, without PCA. The script caps its GPU
allocator at 20% and caches features by image-content hashes. Edit `RUNS` only
after the corresponding evaluation images are complete.

`kid_check.py` uses a degree-3 polynomial kernel, `(x @ y.T / d + 1)^3`. Remove
diagonals only from the within-set matrices. Include every cross-set entry.
The previous cross-diagonal exclusion was a bug: all earlier KID values were
superseded on 2026-11-28. FID was not affected by this particular bug.

The fixed-200 reference uses matched sample IDs. Reported percentile intervals
resample matched generated/GT pairs 500 times. They are exploratory sample
uncertainty summaries, not a test of checkpoint differences and not a guarantee
of generalization. Reusing the same sample on both sides of the unbiased
estimator can yield a small negative value; the relevant algebraic regression
is row-permutation invariance, not an exact-zero self-distance assertion.

`REAL4096` is a historical cache filename for 4096 **training** images, including
11214 Flux-source rows in the full training manifest. The sampled reference
contains 3773 `new` and 323 `flux` rows. These are train-distribution diagnostics;
they are neither a real-only nor an independent held-out reference. Actual
partition sizes are recorded in `kid_stratified.json`.

Known protocol limitations: only 154/200 samples belong to allowed writer/script
slots; Wang Xizhi/running script has no evaluation coverage; the fixed 200 samples
have already informed V5 allocation tuning; the exported GT images are grayscale
while all 95 sampled `new` training images were binary. Absolute scores between
historical binary-GT reports and this grayscale-GT protocol must not be compared
as if they measured the same target domain.
