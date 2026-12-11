# S4 support-temperature pilot

This pilot tests one question: does raising within-slot exposure for low-support
characters improve structure on the fixed 200-item panel? It changes sampling
only. The S4 model, 124,486-row data, 9 writer/script slot masses, FM objective,
optimizer state, LR restart, seed, and total update count stay matched.

## Arms

- `slotcell_a1_control`: exact existing CSV-weighted `WeightedEpochSampler`.
- `slotcell_a05_treat`: select a writer/script slot using its existing total
  CSV weight, then select a character cell with probability proportional to
  `n_cell ** 0.5`, then select an image uniformly inside that cell.

Both arms fork from the verified 100k checkpoint and run to 103k. They use the
same 200-step warmup and 3k cosine schedule at half the configured peak LR.
The panel includes the 100k parent and both 103k arms. All evaluations use the
same CPU-parallel inference code on the 3090 host after training; the GPU stays
free during evaluation. Training and evaluation do not overlap on the GPU.

The control arm calls the legacy sampler directly; the treatment records expected
and observed slot masses plus its expected singleton / 2-4 / 5+ cell mix. The
training launcher uses `flux_klein_clean`; CPU evaluation and comparison use the
separate `s4_cpu_eval` environment with torchvision installed.
On the current training CSV, singleton cells account for an expected 9.0% of
row draws under the control and 18.3% under alpha=0.5. Their per-image expected
exposure multiplier ranges from 1.4x to 4.6x across slots, making the treatment
large enough to measure while preserving every slot's total probability mass.

## Start and resume

`scripts/queue.sh` waits for the existing 100k job to finish normally, confirms
the atomic checkpoint marker and completion record agree, waits for the 3090
GPU to become idle, then prepares and runs the arms serially. A failed or
interrupted arm is resumed from its newest `.pt.done` checkpoint by
`scripts/start.sh`. The queue never kills or pre-empts another process.

## Readout

`compare.py` requires exact `img_id` alignment and fixed support groups from the
training CSV. It reports SSIM, LPIPS, Ink-IoU, skeleton-IoU, fragment ratio and
soft ink overall and for zero, 1-4, and 5+ support, plus paired character-cluster
bootstrap intervals and the Ouyang Xun Kai cases `乘` / `冠`. The eval200 panel
has influenced prior sampling decisions, so these results are diagnostic and
do not count as an independent final test. In the completed 2026-12-02 pilot,
all six overall sqrt-minus-control character-cluster bootstrap intervals crossed
zero; the point estimates did not show a consistent structural benefit. A 3k
single-seed pilot is a directional test, not proof of equivalence, a general
effect, or a finished new model. See
[`SUPPORT_SAMPLING_PILOT.md`](../../../docs/1201/SUPPORT_SAMPLING_PILOT.md) for results.
