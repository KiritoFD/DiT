# Clean V5 training phase

Run on the 3090 host from `/root/Workspace/DiT`. The old V4 run stops through its
SIGTERM handler, which saves the current step and drains the checkpoint writer.

1. `python -m tools.top8_clean_v5_train.prepare` verifies the clean manifest and
   saved V4 checkpoint, writes `train.csv`, `allocation.json`, and `spec.json` in
   `assets/top8_clean_v5_train_20261128`.
2. `nohup setsid bash tools/top8_clean_v5_train/launch.sh > assets/top8_clean_v5_train_20261128/pipeline.log 2>&1 < /dev/null &`
   rebuilds the selected latent cache, then starts the new training phase.

All 124,486 rows come from the audited clean train partition. Review/rejected
rows stay excluded. Unchanged new-data latents are selected into fresh shards
only when original IDs, paths, conditions, and audited pixel hashes match.
Changed cleaned flux images are encoded again with the same VAE transform.

Difficulty is the average of LPIPS and (1 - ink SSIM), aggregated separately for
each allowed writer/script slot over the 35k and 37.5k fixed-200 evaluations.
The slot multiplier is `(difficulty / mean_slot_difficulty)^2`, clipped to
[0.65, 1.6], then normalized. A slot without evaluation coverage receives 1.0.
Within each slot, keep 70% new and 30% cleaned flux when both exist.

The isolated training entry point replaces the old 30% paired sampler with
CSV-weighted draws for every training row, so the requested mixture applies
to the full batch. No pair-ranking objective was enabled in V4. One deterministic
epoch verifies the actual proportions and writes `sampler_verified.json`.

Continue raw weights, EMA, and optimizer from the saved V4 endpoint. Restart the
learning-rate schedule for 20,000 additional steps, 500-step warmup, peak 3e-5
for all three parameter groups, then cosine decay. Preserve the architecture,
batch size, STD conditions, and VAE. Check `pipeline.log`, `cache_complete.json`,
`sampler_verified.json`, and `runs/S4_top8_clean_v5/train.jsonl`.

Fixed eval200 now informs allocation tuning. Its later results cannot be
reported as an independent final test. No claim of quality improvement follows
from changing sampling weights alone.
