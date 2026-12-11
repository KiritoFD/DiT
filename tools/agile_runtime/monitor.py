#!/usr/bin/env python3
"""Read-only 60-second monitor for the isolated kg_s4_agile run."""

from __future__ import annotations

import argparse
import datetime as dt
import json
import os
from pathlib import Path
import subprocess
import time


SESSIONS = ("cpu_etl", "gpu_main")
STAGES = ("cache", "fsoft", "critic", "s4_g3", "field_fm")


def timestamp() -> str:
    return dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z")


def atomic_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + f".{os.getpid()}.tmp")
    with temporary.open("w", encoding="utf-8", newline="\n") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)


def scoped(root: Path, path: Path) -> Path:
    resolved = path.resolve()
    resolved.relative_to(root)
    return resolved


def read_json(path: Path) -> dict:
    if not path.is_file():
        return {"state": "missing", "path": str(path)}
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise TypeError(f"Expected JSON object at {path}")
    return {"state": "present", "path": str(path), "mtime": path.stat().st_mtime, "data": value}


def age_seconds(value: dict) -> int | None:
    data = value.get("data")
    if not data:
        return None
    raw = next((data[key] for key in ("ts", "updated_at", "timestamp", "heartbeat_at") if key in data), None)
    if raw is None:
        return None
    seen = dt.datetime.fromisoformat(str(raw).replace("Z", "+00:00"))
    if seen.tzinfo is None:
        seen = seen.replace(tzinfo=dt.timezone.utc)
    return max(0, int((dt.datetime.now(dt.timezone.utc) - seen).total_seconds()))


def log_record(path: Path) -> dict:
    if not path.is_file():
        return {"state": "missing", "path": str(path)}
    with path.open("rb") as stream:
        stream.seek(max(0, path.stat().st_size - 4096))
        tail = stream.read().decode("utf-8", errors="replace")[-2048:]
    return {"state": "present", "path": str(path), "size_bytes": path.stat().st_size,
            "mtime": path.stat().st_mtime, "tail": tail}


def tmux_sessions() -> dict:
    sessions = {}
    for name in SESSIONS:
        result = subprocess.run(
            ["tmux", "list-panes", "-s", "-t", name, "-F", "#{pane_pid}\t#{pane_current_command}"],
            capture_output=True, text=True, check=False, timeout=10)
        panes = []
        if result.returncode == 0:
            for line in result.stdout.splitlines():
                pid, command = line.split("\t", 1)
                panes.append({"pane_pid": int(pid), "command": command})
        sessions[name] = {"state": "running" if panes else "absent", "panes": panes}
    return sessions


def process_snapshot(pane_roots: set[int], proc_root: Path = Path("/proc")) -> list[dict]:
    processes = {}
    for entry in proc_root.iterdir():
        if not entry.name.isdigit():
            continue
        try:
            raw_stat = (entry / "stat").read_text(encoding="utf-8")
            tail = raw_stat[raw_stat.rfind(")") + 2:].split()
            parent_pid = int(tail[1])
            cwd = str((entry / "cwd").resolve())
            executable = Path(os.readlink(entry / "exe")).name
        except (FileNotFoundError, PermissionError, ProcessLookupError, IndexError, ValueError):
            continue
        processes[int(entry.name)] = {"pid": int(entry.name), "ppid": parent_pid,
                                      "cwd": cwd, "executable": executable}

    owned = set(pane_roots)
    changed = True
    while changed:
        children = {pid for pid, process in processes.items() if process["ppid"] in owned}
        changed = not children.issubset(owned)
        owned.update(children)
    return [processes[pid] for pid in sorted(owned) if pid in processes]


def gpu_snapshot(owned_pids: set[int]) -> dict:
    command = ["nvidia-smi", "--query-gpu=index,uuid,name,utilization.gpu,memory.used,memory.total,temperature.gpu",
               "--format=csv,noheader,nounits"]
    result = subprocess.run(command, capture_output=True, text=True, check=False, timeout=15)
    if result.returncode:
        return {"state": "error", "returncode": result.returncode, "stderr": result.stderr[-1000:]}
    fields = ("index", "uuid", "name", "utilization_percent", "memory_used_mib", "memory_total_mib", "temperature_c")
    devices = [dict(zip(fields, [cell.strip() for cell in line.split(",", 6)]))
               for line in result.stdout.splitlines() if line.strip()]
    process_command = ["nvidia-smi", "--query-compute-apps=pid,process_name,used_memory",
                       "--format=csv,noheader,nounits"]
    process_result = subprocess.run(process_command, capture_output=True, text=True,
                                    check=False, timeout=15)
    processes = []
    if process_result.returncode == 0:
        for line in process_result.stdout.splitlines():
            cells = [cell.strip() for cell in line.split(",", 2)]
            if len(cells) != 3 or not cells[0].isdigit():
                continue
            pid = int(cells[0])
            if pid in owned_pids:
                processes.append({"pid": pid, "process_name": cells[1], "memory_used_mib": cells[2]})
    return {"state": "present", "devices": devices, "owned_compute_processes": processes}


def checkpoint_records(root: Path) -> list[dict]:
    records = []
    for stage in ("fsoft", "critic", "s4_g3", "field_fm"):
        folder = root / stage
        candidates = [folder / "latest.pt", *sorted((folder / "checkpoints").glob("*.pt"))]
        for path in candidates:
            if not path.is_file():
                continue
            record = {"stage": stage, "path": str(path), "size_bytes": path.stat().st_size,
                      "mtime": path.stat().st_mtime}
            marker_path = Path(str(path) + ".done")
            if marker_path.is_file():
                record["marker"] = json.loads(marker_path.read_text(encoding="utf-8"))
            else:
                record["marker"] = None
            records.append(record)
    return records


def cache_progress(root: Path) -> dict:
    cache = root / "cache"
    metadata = read_json(cache / "metadata.json")
    bitmap_path = cache / "valid_bitmap.npy"
    if not bitmap_path.is_file():
        return {"metadata": metadata, "valid_bitmap": {"state": "missing", "path": str(bitmap_path)}}
    import numpy as np

    valid = np.load(bitmap_path, mmap_mode="r")
    result = {"path": str(bitmap_path), "rows": int(valid.size), "valid_rows": int(np.count_nonzero(valid))}
    if metadata["state"] == "present":
        result["total_rows_from_metadata"] = int(metadata["data"]["shape"][0])
    return {"metadata": metadata, "valid_bitmap": result}


def snapshot(args: argparse.Namespace) -> dict:
    root = args.run_root.resolve(strict=True)
    if root.name != "kg_s4_agile":
        raise ValueError(f"Monitor root must end in runs/kg_s4_agile, got {root}")
    logs = {"cpu_etl": log_record(scoped(root, args.cpu_log)),
            "gpu_main": log_record(scoped(root, args.gpu_log))}
    stages = {}
    for stage in STAGES:
        folder = root / stage
        status_file = folder / "status.json"
        heartbeat_file = folder / "heartbeat.json"
        status = read_json(status_file)
        heartbeat = read_json(heartbeat_file)
        stages[stage] = {"status": status, "heartbeat": heartbeat,
                         "heartbeat_age_seconds": age_seconds(heartbeat)}
    tmux = {} if args.no_system else tmux_sessions()
    pane_roots = {pane["pane_pid"] for session in tmux.values() for pane in session["panes"]}
    processes = [] if args.no_system else process_snapshot(pane_roots, args.proc_root)
    owned_pids = {process["pid"] for process in processes}
    gpu = {"state": "disabled"} if args.no_gpu else gpu_snapshot(owned_pids)
    return {"observed_at": timestamp(), "run_root": str(root), "logs": logs, "stages": stages,
            "etl_data_progress": cache_progress(root), "tmux": tmux, "owned_processes": processes,
            "gpu": gpu, "checkpoints": checkpoint_records(root)}


def save_snapshot(root: Path, value: dict) -> None:
    output = root / "monitor"
    atomic_json(output / "latest.json", value)
    with (output / "snapshots.jsonl").open("a", encoding="utf-8", newline="\n") as stream:
        stream.write(json.dumps(value, ensure_ascii=False, separators=(",", ":")) + "\n")
        stream.flush()
        os.fsync(stream.fileno())
    print(json.dumps({"observed_at": value["observed_at"], "processes": len(value["owned_processes"]),
                      "checkpoints": len(value["checkpoints"]), "gpu": value["gpu"]["state"]}), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-root", type=Path, required=True)
    parser.add_argument("--cpu-log", type=Path)
    parser.add_argument("--gpu-log", type=Path)
    parser.add_argument("--proc-root", type=Path, default=Path("/proc"))
    parser.add_argument("--interval", type=int, default=60)
    parser.add_argument("--once", action="store_true")
    parser.add_argument("--no-system", action="store_true", help="skip tmux and scoped process collection")
    parser.add_argument("--no-gpu", action="store_true", help="skip nvidia-smi for local smoke checks")
    args = parser.parse_args()
    if args.interval < 1:
        raise ValueError("interval must be positive")
    root = args.run_root.resolve(strict=True)
    args.cpu_log = args.cpu_log or root / "logs" / "cpu_etl.log"
    args.gpu_log = args.gpu_log or root / "logs" / "gpu_main.log"
    while True:
        save_snapshot(root, snapshot(args))
        if args.once:
            return
        time.sleep(args.interval)


if __name__ == "__main__":
    main()
