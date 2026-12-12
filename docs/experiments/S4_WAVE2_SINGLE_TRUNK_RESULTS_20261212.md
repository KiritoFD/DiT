# S4 Wave2 matched single-trunk classifier results

## Question and frozen comparison

This experiment tests whether image (`M_img`), global stroke/flow (`M_T`), or the full geometry field (`M_full`) best predicts the writer on the same character and script. All arms used the same five-channel stem and trunk (4,991,775 parameters), geometry-v2 source-group split, 113,480 training rows, 8,564 validation rows, batch 64, seed 90, AdamW, 20-epoch cap and patience 5. The serving S4 process (PID 664632, port 7860) remained active throughout; each training process used a separate output directory.

The data cache contains 124,486 completed/valid rows and zero rejects. The active pair comparison excludes the single-writer Huaisu cursive slot, leaving seven writers across Kaishu and Xingshu. The dataset has 1,354 same-script/same-character validation groups; the reported ordered pair decisions reuse those finite validation rows and are not independent examples.

## Results

| Arm | Input channels | Epochs / steps | Best validation loss | Pair 2AFC at best-loss checkpoint | Peak pair 2AFC | Re-sampled pair at best-loss checkpoint |
|---|---|---:|---:|---:|---:|---:|
| `M_img` | `[I]` | 8 / 19,503 | 0.5147 | 89.18% (epoch 2) | 89.32% (epoch 7) | 89.01% |
| `M_T` | `[S,Ũ,Ṽ]` | 12 / 21,276 | 0.5928 | 74.43% (epoch 6) | 84.65% (epoch 10) | 79.59% |
| `M_full` | `[I,S,Ũ,Ṽ,D]` | 13 / 23,049 | 0.5020 | 87.71% (epoch 7) | 89.05% (epoch 11) | 89.89% |

`M_full` has the lowest best validation loss and reaches a similar peak pair score to `M_img`, but it does not establish a reliable improvement over the image-only arm. At the selected best-loss checkpoints, `M_img` is 1.47 percentage points above `M_full` on pair 2AFC. The highest observed pair points differ by only 0.27 points in favor of `M_img`; choosing checkpoints by those peaks would reuse the same validation signal that trained and stopped the runs. `M_T` underperforms both other arms at its best-loss checkpoint, and its pair score varies widely across epochs. Thus the measured result does not support a T-only critic, while the full geometry trunk remains a near-tie candidate rather than a winner.

Across each arm, the re-sampled 1,024-pair result is about 0.80–0.90. These are repeated draws from the same validation groups, not new independent paintings. Per-script results are also imbalanced: the validation set has 4,590 decisions for Xingshu and 41,854 for Kaishu. All source work groups are held out between train and validation, but this is not an author-disjoint split.

To quantify uncertainty at the independent source-work level, the frozen best-loss checkpoints were re-scored pairwise and bootstrapped over the 18 validation `source_group_id` clusters (10,000 paired replicates, seed 20261212). Cluster-bootstrap 95% intervals were M_img [.8004,.9003], M_T [.7352,.8398], and M_full [.8516,.9269]. Paired differences versus M_img were M_T −14.76 pp [−15.82,−3.05] and M_full −1.49 pp [−2.20,+6.78]. This supports a loss for T-only features; the full field remains statistically unresolved against the image arm. Only 18 source/work groups were available after script/writer filtering, so interval precision is limited. The frozen calculation is recorded in `runs/kg_s4_agile_review/pair_cluster_bootstrap.json` and was run by `tools/single_trunk_critic/pair_cluster_bootstrap.py`.

## Character leakage diagnostic

A frozen embedding, train-centroid nearest-cosine probe classified 1,351 held-out `(script, character)` classes from train-derived centroids. Macro script top-1 was 71.59% for `M_img`, 76.15% for `M_T`, and 76.12% for `M_full`. By script, the results were:

| Arm | Kaishu | Xingshu | Macro script top-1 |
|---|---:|---:|---:|
| `M_img` | 74.97% | 68.21% | 71.59% |
| `M_T` | 82.15% | 70.15% | 76.15% |
| `M_full` | 79.76% | 72.48% | 76.12% |

This is a strong character-identity signal in every embedding, especially for the T and full-field inputs. It is a diagnostic on the same source-group split, not an independent leakage-free test. The current implementation records this probe as evidence and does not claim it passes a separate character-leakage gate.

The nearest-centroid accuracy is conditional on classes having at least one training and validation example; 8,560 of 8,564 validation rows were eligible. The centroid prototypes use only training embeddings, and validation rows are scored without updating the model. This probe reveals a large glyph-identity component in all three learned representations, rather than demonstrating that a particular arm is writer-only.

## Decision boundary and artifacts

None of the arms is accepted for generator use. Wave3/S4-G3 remains blocked on an independent author-disjoint pair panel, a character-leakage-controlled analysis, and visual inspection of generated-domain behavior. The proposed 30K generator run is not authorized by this result alone.

The proposed gate was a stable pair 2AFC of at least 75% and a clear win over `M_img`. `M_T` never reaches the first condition at its best-loss point and is dominated by `M_img` on this development pair panel. `M_full` is close to `M_img` at its best-loss checkpoint, but below it by 1.47 points; the two highest single-epoch pair scores are nearly tied and are selected from the same validation set, so they do not satisfy a stable superiority gate. Its character-centroid probe also remains high (76.12% macro versus 71.59% for `M_img`), reinforcing the need for a character-controlled follow-up before interpreting any downstream gain as calligraphic-style transfer.

An additional CPU-visible/GPU-gradient probe reused the 12 retained pair110 images. Fsoft outputs were finite and the input gradient was finite and nonzero (mean absolute magnitude `3.02e-5`). The panel shows Fsoft ink probability close to the hard ink mask, but the predicted skeleton channel is extremely sparse and does not recover a visually useful continuous skeleton. This is only a 12-image subset; no retained `t=0.3` one-step decoded image was available, so it does not complete the proposed 16-image Wave1 audit. The panel and numeric record are `runs/kg_s4_agile_review/pair110_fsoft_4column.png` and `runs/kg_s4_agile_review/pair110_fsoft_probe.json`.

## Implementation and execution corrections

The first `M_img` run reached epoch 0 / step 1,773 and stopped during sampled-pair evaluation because that path supplied CPU FP32 fields to a CUDA model. A second resumed evaluation exposed an FP32/BF16 autocast mismatch. The model now explicitly aligns input dtype to its FP32 stem; pair evaluation moves fields to CUDA and runs against the FP32 model without autocast. Each subsequent resume preserved the saved optimizer and RNG state, and the arm completed normally. Fixes are in commit `34d1eac3`; failed checkpoints remain under the run directory for audit.

During implementation, the shell C2 and Field-FM evidence was re-checked: the earlier T 74.53% number had been withdrawn because it was same-image logit comparison, not cross-image 2AFC; corrected C2 T was 53.21% over 46,444 reused decisions. F1's balanced 12-image panel showed +0.0745 average ink fraction relative to F0 without a stable visual thin-stroke advantage; the 10K Field-FM stage remains a no-go for 30K expansion. The single-trunk Wave2 result is a new, matched development test and does not reverse those separate admissions.

Raw outputs remain on the 3090 in `/root/Workspace/DiT/runs/kg_s4_agile/single_trunk/{M_img,M_T,M_full}/`: `best.pt`, `latest.pt`, `results.json`, `slot_filter.json`, and `config.json`; the immutable 124,486-row geometry cache is in `runs/kg_s4_agile/cache/geometry_structure_v2/`. Checkpoint SHA-256 values are recorded in `checkpoint_sha256.json`. The serving process and weights were not modified.

## Wave3 gate

The proposed gate was a stable pair 2AFC of at least 75% and a clear win over `M_img`. The best-loss `M_T` checkpoint is below 75% and well below `M_img`. `M_full` clears 75%, but does not beat `M_img` at best-loss selection; their peak epochs are validation-selected and do not establish stable superiority. The character-centroid probe also shows substantial glyph identity in every embedding. Therefore, the measured Wave2 result does not release the proposed Wave3 5K S4/G3 run or the later 30K budget. The available 3090 time is returned to the online S4 service after the CPU-only final audit; no training process remains.
