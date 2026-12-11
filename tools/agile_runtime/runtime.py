"""Read-only preflight, checkpoint inspection, and durable run-state helpers."""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import os
import shutil
import sys
from pathlib import Path


def utc_now() -> dt.datetime:
    return dt.datetime.now(dt.timezone.utc)


def iso_time(value: dt.datetime) -> str:
    return value.isoformat(timespec="seconds").replace("+00:00", "Z")


def atomic_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + f".{os.getpid()}.tmp")
    with temporary.open("w", encoding="utf-8", newline="\n") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)


def append_event(path: Path, event: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8", newline="\n") as stream:
        stream.write(json.dumps(event, ensure_ascii=False, separators=(",", ":")) + "\n")
        stream.flush()
        os.fsync(stream.fileno())


def inspect_checkpoint(path: Path, required: list[str], verify_sha: bool) -> dict:
    import torch

    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    if not isinstance(checkpoint, dict):
        raise TypeError(f"Checkpoint root must be dict, got {type(checkpoint).__name__}")
    missing = [key for key in required if key not in checkpoint]
    marker_path = Path(str(path) + ".done")
    marker = json.loads(marker_path.read_text(encoding="utf-8")) if marker_path.is_file() else None
    size = path.stat().st_size
    if marker is not None:
        if marker.get("size") != size:
            raise ValueError(f"Checkpoint marker size {marker.get('size')} != file size {size}")
        if marker.get("atomic") is not True:
            raise ValueError("Checkpoint completion marker does not declare atomic publication")
    digest = None
    if verify_sha:
        hasher = hashlib.sha256()
        with path.open("rb") as stream:
            for chunk in iter(lambda: stream.read(1 << 20), b""):
                hasher.update(chunk)
        digest = hasher.hexdigest()
        if marker is not None and marker.get("sha256") != digest:
            raise ValueError("Checkpoint SHA-256 differs from completion marker")
    return {
        "path": str(path.resolve()),
        "size_bytes": size,
        "root_keys": sorted(checkpoint),
        "required_keys": required,
        "missing_required_keys": missing,
        "marker": marker,
        "sha256": digest,
        "ok": not missing,
    }


def preflight(run_root: Path, parent_checkpoint: Path | None, min_free_gib: float,
              required_dirs: list[str]) -> dict:
    run_root.mkdir(parents=True, exist_ok=True)
    usage = shutil.disk_usage(run_root)
    free_gib = usage.free / (1024 ** 3)
    missing_dirs = [name for name in required_dirs if not (run_root / name).is_dir()]
    parent = None
    if parent_checkpoint is not None:
        if not parent_checkpoint.is_file():
            raise FileNotFoundError(parent_checkpoint)
        parent = {"path": str(parent_checkpoint.resolve()), "size_bytes": parent_checkpoint.stat().st_size}
    return {
        "run_root": str(run_root.resolve()),
        "disk_total_bytes": usage.total,
        "disk_free_bytes": usage.free,
        "disk_free_gib": round(free_gib, 3),
        "minimum_free_gib": min_free_gib,
        "disk_ok": free_gib >= min_free_gib,
        "required_dirs": required_dirs,
        "missing_dirs": missing_dirs,
        "parent_checkpoint": parent,
        "ok": free_gib >= min_free_gib and not missing_dirs,
    }


def heartbeat(state_dir: Path, source: str, detail: str) -> dict:
    timestamp = iso_time(utc_now())
    event = {"ts": timestamp, "source": source, "level": "info", "event": "heartbeat", "detail": detail}
    atomic_json(state_dir / "heartbeat.json", event)
    append_event(state_dir / "work.jsonl", event)
    return event


def status(state_dir: Path, stall_seconds: int) -> dict:
    progress_path = state_dir / "progress.json"
    heartbeat_path = state_dir / "heartbeat.json"
    progress = json.loads(progress_path.read_text(encoding="utf-8")) if progress_path.is_file() else None
    last_seen = json.loads(heartbeat_path.read_text(encoding="utf-8")) if heartbeat_path.is_file() else None
    age_seconds = None
    stalled = True
    if last_seen is not None:
        seen = dt.datetime.fromisoformat(last_seen["ts"].replace("Z", "+00:00"))
        age_seconds = max(0, int((utc_now() - seen).total_seconds()))
        stalled = age_seconds > stall_seconds
    return {
        "state_dir": str(state_dir.resolve()),
        "progress": progress,
        "last_heartbeat": last_seen,
        "heartbeat_age_seconds": age_seconds,
        "stall_threshold_seconds": stall_seconds,
        "stalled": stalled,
        "status": "missing" if progress is None else ("stalled" if stalled else progress["status"]),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)

    check = commands.add_parser("preflight", help="inspect disk, run directories, and parent checkpoint path")
    check.add_argument("--run-root", type=Path, required=True)
    check.add_argument("--parent-checkpoint", type=Path)
    check.add_argument("--min-free-gib", type=float, default=80)
    check.add_argument("--required-dir", action="append", default=[])
    check.add_argument("--report", type=Path)

    ckpt = commands.add_parser("checkpoint", help="load and inspect checkpoint state keys")
    ckpt.add_argument("--path", type=Path, required=True)
    ckpt.add_argument("--require-key", action="append", default=[])
    ckpt.add_argument("--verify-sha", action="store_true", help="hash the full checkpoint file")

    beat = commands.add_parser("heartbeat", help="atomically update heartbeat.json and append work.jsonl")
    beat.add_argument("--state-dir", type=Path, required=True)
    beat.add_argument("--source", default="agile-runtime")
    beat.add_argument("--detail", required=True)

    show = commands.add_parser("status", help="read progress and report heartbeat staleness")
    show.add_argument("--state-dir", type=Path, required=True)
    show.add_argument("--stall-seconds", type=int, default=7200)
    args = parser.parse_args()

    if args.command == "preflight":
        result = preflight(args.run_root, args.parent_checkpoint, args.min_free_gib, args.required_dir)
        if args.report:
            atomic_json(args.report, result)
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return 0 if result["ok"] else 2
    if args.command == "checkpoint":
        result = inspect_checkpoint(args.path, args.require_key, args.verify_sha)
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return 0 if result["ok"] else 2
    if args.command == "heartbeat":
        print(json.dumps(heartbeat(args.state_dir, args.source, args.detail), ensure_ascii=False))
        return 0
    result = status(args.state_dir, args.stall_seconds)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 2 if result["stalled"] else 0


if __name__ == "__main__":
    sys.exit(main())
