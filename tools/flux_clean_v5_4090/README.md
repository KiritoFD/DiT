# Clean V5 images with FLUX.2 Klein 4B on ssh 4090

Source: audited `top8_clean_v5_final2_20261128/train.csv`, 124,486 images.
Only the train partition transfers. Review/rejected inputs remain excluded.

`staging.py pack` runs on 3090. Copy its archive and `transfer.json` to
`/root/Workspace/DiT_clean_v5_20261128/setup` on 4090, then run
`staging.py receive`. The receiver checks the archive SHA256, every image's
grayscale pixel hash, row count, and the existing uniform embedding checksum.

`prompt.txt` is the previous quality-cleaning prompt with the character/script
sentence removed. The identical precomputed embedding is copied from 3090;
no character, writer, or script labels enter model conditioning. Labels are
retained in metadata only. Inference loads neither text encoder nor tokenizer.

Model components download independently to `/root/Workspace/models/FLUX.2-klein-4B`.
The isolated environment inherits Torch from cu121 without changing that env.
`launch.sh` waits for setup and a free GPU, preserving unrelated work. Launch:

```sh
nohup setsid bash /root/Workspace/DiT_clean_v5_20261128/tools/launch.sh \
 > /root/Workspace/DiT_clean_v5_20261128/setup/cleaning.log 2>&1 < /dev/null &
```

Generation uses 512 square, four steps, guidance 1, BF16, batches of eight,
one independent input reference per item, and deterministic path-derived seeds.
Outputs are separate `output/native512` and `output/train256` trees. Original
inputs stay intact. The first sixteen outputs cover eight writers; see
`output/preview16.png`. `completed.jsonl` supports resuming completed work;
`status.json` reports measured throughput, memory and remaining time. A final
`output/train.csv` is written only after all images finish. Generated outputs
are cleaning candidates; changing character structure remains possible and
must be checked before replacing a training set.

Performance upgrade: `performance/io_pipeline.py` prefetches eight batches in
bounded RAM, saves PNGs with four output threads and commits the journal only
after both files finish. PNG compression level 1 preserves pixels. SIGTERM
finishes the active inference and drains pending saves. Status throughput and
ETA use saved-image wall time. `performance/benchmark.py` checks a fixed set of
32 images across batch sizes, batched VAE and regional transformer compilation;
it records time, memory and output differences before writing `selected.json`.
The launcher reuses this measured selection and persistent compiler caches.

Torch 2.5 regional compilation initially failed with `CacheLimitExceeded`:
each layer owned a distinct stateless attention processor, so identity guards
created more than eight graphs. `compile_transformer` verifies empty instance
state and shares processors by class before compiling. The targeted rerun
is `benchmark.py --compile-only`; the actual 32-image inference and first-16
pixel/mask comparison verify both compilation and output agreement. Failed
batch-32 and initial compilation records remain in `results.json`.
