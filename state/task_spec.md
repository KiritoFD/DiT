# S4 Agile Orchestrator task specification

## Objective

Implement the six-day single-card RTX 3090 research sprint described in the 2026-12-11 execution proposal. The first deliverable is an auditable vertical slice from geometry assets to a runnable S4 route and a bounded Field-FM comparison. Code, data, and training claims must be backed by real files, commands, and measurements.

## Scope

1. Day 0: isolate the run root, verify disk and parent checkpoint contracts, and protect the serving checkout.
2. Sprint 1: build or reuse a deterministic 128x128 five-channel geometry cache, manifest, attributes, and a runnable Fsoft distillation path.
3. Sprint 2: provide the C2 critic with physically blocked G/T/B branches, a real data contract, training entry point, and validation measurements.
4. Sprint 3: provide the three-route S4 adapter, time windows, auxiliary gradient budget, startup hard assertions, checkpoint publication, and fixed-panel evaluation hooks.
5. Sprint 4: provide bounded F0/F1 Field-FM training and a predeclared go/no-go comparison.
6. Keep the root ledgers (`training.md`, `ckpts.md`, `Data.md`, and `Disk.md`) consistent at every reported state transition. This task owns the protocol and state files; stage workers own their implementation files.

## Acceptance criteria

- Every stage has a checked-in specification, a machine-readable state record, and a reproducible smoke command.
- Missing assets, incompatible shapes, invalid checkpoint markers, and failed hard assertions stop the stage with a raw error. No synthetic success or silent fallback is accepted.
- Large assets are found locally or deterministically rebuilt before any transfer is considered. Files above 1 MiB are registered by path and size in readiness records; small identity files retain SHA256.
- No stage is called complete until its expected artifact, command output, and validation result are recorded. A plan, process ID, or file existence alone is not evidence of completion.
- Stage transitions are explicit: `planned -> active -> blocked|validated -> complete`. A failed gate preserves logs and recovery artifacts and does not trigger destructive cleanup.
- The final report separates measured results, hypotheses, and unrun work. It records GPU, seed, dataset identity, checkpoint identity, and protocol for each number.

## Operating rules

- The serving checkout and unrelated GPU jobs are read-only and protected.
- New run artifacts live under the stage-specific run root selected by the Day 0 audit. Do not write training outputs into the serving tree.
- Keep one source of truth for each state file. Update state through `tools/s4_agile_state/update.py` so timestamps and append-only logs remain aligned.
- A worker may modify only its assigned files. The orchestrator integrates only after a clean diff review and a smoke check.
- Do not claim a 3090 run, a visual win, or a metric threshold until the result is present in a saved artifact and independently checked.

## State and evidence

- `state/progress.json`: current stage, status, counters, and last event.
- `state/findings.jsonl`: append-only factual findings with source and evidence.
- `state/directions_tried.json`: structural directions already attempted, used to prevent repetitive loops.
- `state/iteration_log.jsonl`: per-iteration decisions and validation outcomes.
- `state/logs/`: worker, orchestrator, and heartbeat records.
- `docs/experiments/S4_AGILE_EXECUTION_20261211.md`: human-readable plan and gate contract.

## Stop and recovery policy

Stop the affected stage on a logic failure, NaN/Inf, shape or identity mismatch, invalid checkpoint, or loss of the required evidence path. Preserve the last valid checkpoint and logs, record the raw error, and pivot the structural constraint after repeated failures. Do not kill unrelated work, delete recovery artifacts, or rewrite a failed result as a pass.
