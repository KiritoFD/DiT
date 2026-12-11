# S4 agile state helper

`update.py` is the only writer for the stage state contract. It intentionally lets malformed JSON, unknown stage names, invalid transitions, and filesystem errors raise immediately.

Examples from the repository root:

```powershell
python tools/s4_agile_state/update.py stage day0 active --detail "audit started"
python tools/s4_agile_state/update.py finding day0 validated "state initialized" --evidence state/progress.json
python tools/s4_agile_state/update.py event decision "protect serving tree" "serving checkout remains read-only"
```

The script atomically replaces `state/progress.json` and appends JSONL audit records. It does not start jobs, kill processes, or infer completion from a PID.
