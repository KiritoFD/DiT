"""Update the S4 agile state without hiding errors.

This is a small append-only state helper. It writes JSON atomically and appends
JSONL events so a crashed worker leaves a readable audit trail.
"""

from __future__ import annotations

import argparse
import json
import os
from datetime import datetime, timezone
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
STATE = ROOT / "state"
PROGRESS = STATE / "progress.json"


def now() -> str:
    return datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def write_atomic(path: Path, value: object) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def append_jsonl(path: Path, value: dict) -> None:
    with path.open("a", encoding="utf-8", newline="\n") as handle:
        handle.write(json.dumps(value, ensure_ascii=False, separators=(",", ":")) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    stage = subparsers.add_parser("stage", help="set one stage status")
    stage.add_argument("name", choices=("day0", "sprint1_memmap_fsoft", "sprint2_c2", "sprint3_s4_route", "sprint4_field_fm", "closeout"))
    stage.add_argument("status", choices=("planned", "active", "blocked", "validated", "complete"))
    stage.add_argument("--detail", required=True)

    finding = subparsers.add_parser("finding", help="append one factual finding")
    finding.add_argument("stage")
    finding.add_argument("kind", choices=("measured", "validated", "hypothesis", "blocked"))
    finding.add_argument("detail")
    finding.add_argument("--evidence", action="append", default=[])

    event = subparsers.add_parser("event", help="append one orchestration event")
    event.add_argument("level", choices=("info", "warn", "error", "decision"))
    event.add_argument("event")
    event.add_argument("detail")

    args = parser.parse_args()
    progress = read_json(PROGRESS)
    timestamp = now()

    if args.command == "stage":
        old_status = progress["stages"][args.name]
        progress["stages"][args.name] = args.status
        progress["active_stage"] = args.name
        progress["last_event"] = args.detail
        progress["updated_at"] = timestamp
        write_atomic(PROGRESS, progress)
        append_jsonl(STATE / "iteration_log.jsonl", {"ts": timestamp, "stage": args.name, "from": old_status, "to": args.status, "detail": args.detail})
        append_jsonl(STATE / "logs" / "orchestrator.jsonl", {"ts": timestamp, "level": "info", "event": "stage_status", "detail": f"{args.name}: {old_status} -> {args.status}; {args.detail}"})
        return

    if args.command == "finding":
        finding_record = {"ts": timestamp, "stage": args.stage, "kind": args.kind, "detail": args.detail, "evidence": args.evidence}
        append_jsonl(STATE / "findings.jsonl", finding_record)
        progress["total_findings"] += 1
        progress["updated_at"] = timestamp
        progress["last_event"] = args.detail
        write_atomic(PROGRESS, progress)
        return

    append_jsonl(STATE / "logs" / "orchestrator.jsonl", {"ts": timestamp, "level": args.level, "event": args.event, "detail": args.detail})
    progress["updated_at"] = timestamp
    progress["last_event"] = args.detail
    write_atomic(PROGRESS, progress)


if __name__ == "__main__":
    main()
