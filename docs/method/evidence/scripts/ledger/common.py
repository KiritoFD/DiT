from __future__ import annotations

import csv,hashlib,json,re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[5]
OUT = ROOT / "docs/method"
LEGACY = ROOT / "docs/experiments/all_runs_20261005.csv"
POINTS = ROOT / "assets/ledger/points_all.csv"
SUMMARY = ROOT / "assets/ledger/runs_all.csv"
HETERO = ROOT / "tools/all_experiments_eval.json"
REGISTRY = ROOT / "assets/registry/runs.csv"
RUN_FIELDS = ['run_id', 'family', 'historical_names', 'alias_of', 'record_type', 'status', 'status_basis', 'date_actual', 'hardware', 'model', 'parameters', 'parent_checkpoint', 'parent_sha256', 'data_version', 'data_sha256', 'vae_contract', 'conditioning', 'objective', 'optimizer', 'learning_rate_and_schedule', 'batch_global_micro', 'precision', 'ema', 'seed', 'steps_planned', 'steps_requested', 'steps_actual', 'stop_flag', 'evaluation_protocol', 'evaluation_metrics', 'checkpoint', 'checkpoint_sha256', 'evidence_grade', 'evidence_paths', 'conclusion', 'limitations']
LINK_FIELDS = ['source_type', 'source_key', 'source_file', 'source_row', 'run_id', 'link_rule', 'confidence', 'unresolved_reason']
OBS_FIELDS = ['run_id', 'source_key', 'source_file', 'source_row', 'protocol', 'step', 'n', 'metrics_json', 'metric_source']

def load_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def rel(path):
    return path.resolve().relative_to(ROOT).as_posix()


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def dump_csv(path, fields, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="raise")
        writer.writeheader()
        writer.writerows(rows)


def make_run(run_id, family, name, record_type, status, basis, **kwargs):
    row = {field: "" for field in RUN_FIELDS}
    row.update(run_id=run_id, family=family, historical_names=name, record_type=record_type, status=status, status_basis=basis)
    row.update(kwargs)
    return row


def source_link(source_type, source_key, path, row, run_id, rule, confidence, reason=""):
    return dict(source_type=source_type, source_key=source_key, source_file=path, source_row=row, run_id=run_id, link_rule=rule, confidence=confidence, unresolved_reason=reason)


def parse_time(path):
    hits = re.findall(r"20\d{6}-\d{6}", path.replace("\\", "/"))
    return hits[-1] if hits else ""
