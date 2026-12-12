# S4 Wave2 matched single-trunk classifier results

> **Correction, 12 December 2026.** The original tables below report within-image writer choices. The [frozen cross-image replay](s4_3090_20261212/replay.md) holds the target writer fixed and compares two images. M_img, M_T and M_full scored 90.30%, 79.31% and 88.88%. M_full led by 4.16 percentage points in Xingshu and trailed by 2.03 points in Kaishu. The original 18-cluster intervals assign both decisions to the left image and do not apply to this replay. The [updated assessment](../../1212.md) also revisits Fsoft skeleton connectivity.

## Question and frozen comparison

This experiment tests whether image (`M_img`), global stroke/flow (`M_T`), or the full geometry field (`M_full`) best predicts the writer on the same character and script. All arms used the same five-channel stem and trunk (4,991,775 parameters), geometry-v2 source-group split, 113,480 training rows, 8,564 validation rows, batch 64, seed 90, AdamW, 20-epoch cap and patience 5. The serving S4 process (PID 664632, port 7860) remained active throughout; each training process used a separate output directory.

The data cache contains 124,486 completed/valid rows and zero rejects. The active pair comparison excludes the single-writer Huaisu cursive slot, leaving seven writers across Kaishu and Xingshu. The dataset has 1,354 same-script/same-character validation groups; the reported ordered pair decisions reuse those finite validation rows and are not independent examples.

## Results

| Arm | Input channels | Validation records / final steps | Best validation loss | Same-image choice at best-loss checkpoint | Peak same-image choice | Re-sampled pair at best-loss checkpoint |
|---|---|---:|---:|---:|---:|---:|
| `M_img` | `[I]` | 8 / 19,503 | 0.5147 | 89.18% (epoch 2) | 89.32% (epoch 7) | 89.01% |
| `M_T` | `[S,Ũ,Ṽ]` | 12 / 21,276 | 0.5928 | 74.43% (epoch 6) | 84.65% (epoch 10) | 79.59% |
| `M_full` | `[I,S,Ũ,Ṽ,D]` | 13 / 23,049 | 0.5020 | 87.71% (epoch 7) | 89.05% (epoch 11) | 89.89% |

`M_full` has the lowest validation loss. At the selected checkpoints, `M_img` leads `M_full` by 1.47 percentage points on the same-image writer choice. Their peak scores differ by 0.27 points, but selecting peaks would reuse the development set. `M_T` trails both arms. The first recorded validation for `M_img` was at step 7,092 after interrupted attempts, so the eight validation records do not represent eight equal training epochs.

Across each arm, the re-sampled 1,024-pair result is about 0.80–0.90. These are repeated draws from the same validation groups, not new independent paintings. Per-script results are also imbalanced: the validation set has 4,590 decisions for Xingshu and 41,854 for Kaishu. All source work groups are held out between train and validation, but this is not an author-disjoint split.

The original bootstrap used 10,000 replicates and seed 20261212. It assigned both decisions to the first image’s source group. This makes the 18-group result dependent on row order. We withdraw the interval-based interpretation. The historical output remains in `runs/kg_s4_agile_review/pair_cluster_bootstrap.json`.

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

The original rule required stable performance at or above 75% and a clear win over M_img. On the fixed-writer replay, M_T exceeds the numerical floor but trails M_img. M_full also trails overall. Both require fresh data before a generator decision.

On 12 retained pair110 images, the ink-channel mean produced finite nonzero input gradients (mean absolute magnitude `3.02e-5`). The original hard-mask statistic measured ink coverage. Re-extracting reference skeletons yielded 87.92% pixel F1 and 101 predicted versus 33 reference connected components at threshold 128. No retained `t=0.3` one-step decode was available.

## Implementation and execution corrections

The first `M_img` run reached epoch 0 / step 1,773 and stopped during sampled-pair evaluation because that path supplied CPU FP32 fields to a CUDA model. A second resumed evaluation exposed an FP32/BF16 autocast mismatch. The model now explicitly aligns input dtype to its FP32 stem; pair evaluation moves fields to CUDA and runs against the FP32 model without autocast. Each subsequent resume preserved the saved optimizer and RNG state, and the arm completed normally. Fixes are in commit `34d1eac3`; failed checkpoints remain under the run directory for audit.

C2 T scored 53.21% on the full same-image comparison and 61.13% on the fixed-writer cross-image comparison. The earlier 74.53% representative-row estimate remains withdrawn. Field-FM F1 increased mean ink coverage by 7.45 percentage points over F0 on the 12-image panel.

Raw outputs remain on the 3090 in `/root/Workspace/DiT/runs/kg_s4_agile/single_trunk/{M_img,M_T,M_full}/`: `best.pt`, `latest.pt`, `results.json`, `slot_filter.json`, and `config.json`; the immutable 124,486-row geometry cache is in `runs/kg_s4_agile/cache/geometry_structure_v2/`. Checkpoint SHA-256 values are recorded in `checkpoint_sha256.json`. The serving process and weights were not modified.

## Wave3 gate

The Wave3 5K and 30K runs remain on hold. The next comparison should test the Xingshu result on new source works with equal weighting of writer pairs.
