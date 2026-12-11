# 5-script factorized 3-condition experiment

> Historical experiment index. Local configs/logs preserve observations, while the canonical ledger labels formal V1 `PARTIAL` and the latent-structure continuation `SMOKE_PROFILE`. This document does not upgrade their status. Historical sample-sheet paths are absent from this checkout.

## Question and data contract

Test generalization to an unseen `(calligrapher, script, character)` triple when each factor and every pairwise edge are seen during training. The clean composition stratum therefore holds out the triple, not its three factors or pairwise relations.

- 147,841 rows; 93,738 unique triples across 35,516,430 configured cells (0.264% observed coverage).
- 81.98% of observed triples contain one image; sparse support limits conclusions.
- Baseline `exp_s_assets.json`: legacy concatenation MLP, 36.16M trainable parameters, random sampler, no EMA or structural loss. Stopped cleanly near 25,760/epoch 39; last complete checkpoint was `0025000.pt`. Mixed-100 free-sampling performance peaked around 10k–15k and regressed at 20k.

## Formal V1 contract

V1 used a DiT-S/2 latent backbone, replacing the joint condition MLP with factorized additive projections (calligrapher/script/character dimensions 128/32/192 into hidden 384).

- Condition masks: 75% full, 10% all-null, 15% exactly one factor null.
- Factor-balanced sampler: character exponent 0.35 and calligrapher 0.15. The rejected 0.5/0.25 proposal gave 33.2× maximum row weight and 54.9% unique-row coverage per sampled epoch. Selected settings cap maximum weight at 10.3×, cover 59.7%, and raise median exposure 10→15 per character and 5→13 per calligrapher.
- AdamW weight decay .02; 500-step warmup, cosine decay to 10% LR; global batch 224, seed 0; EMA .9999 with update-count warmup. No Canny/Skeleton loss.
- Fixed auto-eval: [`clean_unseen_triple_100.csv`][eval], N=100 (20 per script), DDIM-50, CFG=4, seed=0.
- Four tests passed: factorized forward/CFG shapes, all-null mask, sampler determinism/tail weighting, and non-preload latent lookup. The last test exposed and fixed a pre-existing `_get_latent` method bug; formal V1 still used preload.

Formal runtime config: [resolved_config.json][v1cfg]. Runtime observations: [log.txt][v1log]. Earlier same-name runtime `154610` lacked EMA warmup and is a separate `PARTIAL` ledger identity, not a V1 ablation.

## Structural-loss decision and launch correction

Differentiable VAE decode backward OOMed with Canny+Skeleton at batch 64 (22.43 GiB allocated) and batch 32 (21.30 GiB allocated, 22.89 GiB reserved). No-structure batch 224 ran at 3.54 steps/s and 19.20 GiB peak reserved, close to legacy throughput. These losses supervise observed geometry, not factor composition, so V1 kept them off.

The first 2k launch used fixed EMA; its early diagnostic had healthy online loss (~.096) but invalid EMA MSE 3.2513 / SSIM .0302 because EMA still contained about 81.9% initial weights. It was stopped and retained as infrastructure evidence. The formal warmup run is a separate runtime, not a model comparison.

## Formal V1 measurements

The formal log records checkpoints/evaluations every 2k, reaches 20k, and reports a clean stop. The ledger still labels this runtime `PARTIAL`. Although the log names an endpoint checkpoint, `assets/results/.../0020000.pt` is absent in this checkout, so its weight identity cannot be independently recovered here.

| Step | MSE | SSIM | Coverage / observation |
|---:|---:|---:|---|
| 2k | 1.49122 | .31829 | EMA-warmup endpoint; block/ink-blob artifacts |
| 4k | 1.09868 | .43136 | same fixed N=100 protocol |
| 6k | 1.06167 | .43805 | improvement slowed |
| 8k | 1.03357 | .44684 | difficult examples still miss strokes |
| 10k | 1.02764 | .45251 | near plateau |
| 12k | 1.01722 | .45602 | 147,832/147,841 rows seen |
| 14k | 1.01751 | .45607 | 147,840/147,841 rows seen |
| 16k | 1.01425 | .45655 | all rows seen at least once |
| 18k | 1.00873 | .45779 | best SSIM; marginal gain |
| 20k | 1.00497 | .45762 | best MSE; selected as V2 base in run log |

Deterministic sampler replay: 147,825 rows seen at 10k, one unseen at 14k, all seen at 16k. At 20k, minimum/first-percentile/tenth-percentile/median exposures were 1/9/15/26. With-replacement sampling does not guarantee repeated exposure of every row.

Pixel metrics improved and plateaued; visual review reported missing strokes and occasional solid ink blobs. This does not verify compositional generalization. Ten historical images `assets/factorized-v1-step002000.png` through `...020000.png` are absent; no current claim relies on viewing them.

## Decoder-free evaluator and latent-structure probes

An image evaluator had obsolete category sizes. A separate local latent evaluator was trained only for relative checkpoint diagnostics (2,794,730 parameters, eight epochs, deterministic 5% validation): character top-1/top-5 53.67%/76.76%; calligrapher 57.60%/78.76%; script 86.58%. These are not OCR or absolute quality claims.

A deterministic 512-example latent diagnostic compared latent-gradient energy to pooled structure maps. Canny pooled/per-image Pearson and equal-density IoU were .5452/.5197/.5558; Skeleton .3542/.3341/.2092. The local frozen probe [`best.pt`][probe] used 38,562 parameters, five epochs, RTX 4070 Laptop, and .143 GiB peak; held-out Canny/Skeleton IoU was .97649/.89444. This supports probe feasibility, not generated-image quality.

The remote B224 structure smoke [config/log][smoke] resumed the V1 20k checkpoint, ran its configured 20 steps, and stopped cleanly. It used 19.47 GiB peak and 3.44 steps/s; latent Canny/Skeleton contributions were .0086–.0090/.0024–.0029 (about 15% of diffusion loss). The ledger marks it `SMOKE_PROFILE`.

A separate latent Canny/Skeleton continuation [config/log][v2log] actually reached 24k and reported MSE 1.00220 / SSIM .4503 before a clean stop. It used loss weights .05/.005 and `max_t=500`; ledger status remains `SMOKE_PROFILE`, so it is not an accepted V2 quality comparison. The original 4k fine-tune plan is not evidence that a 4k run was the observed endpoint.

Local V2 code (kept off during V1) added latent Canny gradient consistency, frozen-probe BCE+Dice skeleton loss, a timestep cap, 32x32 pooled map preload, and separate raw/weighted logging. Seven implementation tests passed; that does not change the runtime status above.

## Reproducibility boundary and conclusion

Primary evidence is the resolved config/logs, evaluation CSV, frozen probe, and source-link/ledger runtime identities. The baseline, warmup launch, formal V1, 20-step structure smoke, and 24k continuation are separate identities. Do not merge them by shared experiment name, recover an absent endpoint SHA from the log, or upgrade ledger states from prose.

Safe conclusion: factor-balanced additive conditioning trained stably and improved this fixed pixel panel through the 20k log endpoint, while pixel gains plateaued and visual structural failures remained. The local endpoint checkpoint is absent and canonical status remains `PARTIAL`; verified compositional generalization is not established. Latent structural supervision showed a smoke-path feasibility signal and remains a separate follow-up.

[eval]: ../../assets/eval_strata/clean_unseen_triple_100.csv
[v1cfg]: ../../results/5script/compositional/20260815-155912-s2-factorized-add-balanced-ema-no-struct-v1/resolved_config.json
[v1log]: ../../results/5script/compositional/20260815-155912-s2-factorized-add-balanced-ema-no-struct-v1/log.txt
[probe]: ../../assets/structure_probes/20260815-latent32-canny-skel-width32-depth2-v1/best.pt
[smoke]: ../../results/5script/probes/20260815-174444-s2-factorized-latent-struct-b224-probe-from20k/resolved_config.json
[smoke/log]: ../../results/5script/probes/20260815-174444-s2-factorized-latent-struct-b224-probe-from20k/log.txt
[v2log]: ../../results/5script/compositional/20260815-174722-s2-factorized-latent-canny-skel-probe-ft-from20k-v2/resolved_config.json
[v2log/log]: ../../results/5script/compositional/20260815-174722-s2-factorized-latent-canny-skel-probe-ft-from20k-v2/log.txt
