# Matched single-trunk Wave2 experiment

This is a fresh three-arm experiment on the structure-v2 geometry cache. All arms use the same five-channel input tensor and the same CNN trunk and heads (4,991,775 parameters at seven writer slots); unselected input channels are zeroed at the stem. Thus M_img, M_T, and M_full hold capacity and initialization shape fixed while changing which observed channels are available.

- `M_img` exposes `[I,0,0,0,0]`.
- `M_T` exposes `[0,S,U_tilde,V_tilde,0]`.
- `M_full` exposes `[I,S,U_tilde,V_tilde,D]`.

The reader keeps source-group train/validation split fixed. Single-writer scripts (Huaisu cursive) and unseen writer/script validation slots are recorded and excluded from the classifier loss. Every run has its own seed-90 stream and output path. The batch sampler forces same-script/same-character cross-writer pairs, and each epoch reports both a complete-pair matrix and 1,024 re-sampled validation pair decisions split by script. The latter are repeated decisions over a finite validation set, not new independent images.

The configured budget is 20 epochs, with patience 5. Checkpoints atomically include model, optimizer, RNG, epoch, and batch offset so an interrupted arm can resume from its own latest checkpoint without changing the other arms.

```powershell
python -m tools.single_trunk_critic.smoke
python -m tools.single_trunk_critic.train --config tools/single_trunk_critic/configs/m_img.json
python -m tools.single_trunk_critic.train --config tools/single_trunk_critic/configs/m_t.json
python -m tools.single_trunk_critic.train --config tools/single_trunk_critic/configs/m_full.json
```

Training is deliberately not launched by the implementation commit; run the arms serially on the RTX 3090 after the active Field-FM F1 run releases the GPU. None is generator-admissible until an independently evaluated 2AFC, frozen-embedding character-leakage probe, and visual evidence pass.
