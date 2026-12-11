# S4 Agile Runtime

Portable state and preflight helpers for the S4 agile plan. The inspection commands do not query, stop, or restart GPU processes or services. `preflight` creates only its explicitly named run root and optional report; `checkpoint` loads a checkpoint on CPU and does not change it; `heartbeat` writes only under the requested state directory.

```powershell
python -m tools.agile_runtime.runtime preflight --run-root .\runs\kg_s4_agile --min-free-gib 80 --required-dir cache --required-dir fsoft --required-dir critic --required-dir s4_g3 --required-dir field_fm --report .\runs\kg_s4_agile\preflight.json
python -m tools.agile_runtime.runtime checkpoint --path .\0110000.pt --require-key raw --require-key ema --require-key optimizer
python -m tools.agile_runtime.runtime heartbeat --state-dir .\state --detail "Sprint 1 cache builder started"
python -m tools.agile_runtime.runtime status --state-dir .\state --stall-seconds 7200
```

`checkpoint` reports exact root keys and required-key gaps. `--verify-sha` hashes the complete checkpoint and should be used only when the checkpoint's size makes that cost acceptable. If a `.pt.done` marker exists, the helper verifies its declared size and `atomic` flag; hashing also checks its SHA-256. A checkpoint without optimizer state is reported as such so a fresh optimizer can be selected deliberately.

Status is read-only. It marks absent heartbeat or heartbeat age above the supplied threshold as stalled, but never restarts a process. Heartbeats use UTC timestamps and atomic JSON replacement, while the append-only `work.jsonl` records each pulse.

## 3090 monitor

`monitor.py` is a separate observer for the isolated `runs/kg_s4_agile` tree. It reads the two task logs, stage `status.json` and `heartbeat.json` files, the cache metadata and `valid_bitmap.npy`, published checkpoints and markers, the `cpu_etl`/`gpu_main` tmux panes, and GPU/process snapshots. It never sends a signal, kills a process, edits a stage file, or restarts a session. Process ownership is limited to descendants of those two named tmux panes; GPU data is the read-only `nvidia-smi` summary.

On the 3090, run it in the project checkout:

```bash
python -m tools.agile_runtime.monitor \
  --run-root /root/Workspace/DiT/runs/kg_s4_agile \
  --interval 60
```

Each observation is atomically written to `monitor/latest.json` and appended to `monitor/snapshots.jsonl`. The default logs are `logs/cpu_etl.log` and `logs/gpu_main.log`; `--cpu-log` and `--gpu-log` may point to alternate files, but both paths must remain below the run root. Use `--once --no-system --no-gpu` for a local filesystem smoke check. The data proxy is reported from `cache/status.json` when present and from `cache/metadata.json` plus the memory-mapped `valid_bitmap.npy` when the builder has only published those files. Fsoft status is read from `fsoft/status.json` and its heartbeat from `fsoft/heartbeat.json`; the expected fields include `cache_dir`, `rows_seen`, `total_rows`, `train_rows`, `complete`, `step`, `epoch`, and `status`.
