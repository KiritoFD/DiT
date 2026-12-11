from __future__ import annotations

import csv, hashlib, json, re
from collections import Counter, defaultdict
from pathlib import Path
from .common import *

ROOT = Path(__file__).resolve().parents[5]
OUT = ROOT / "docs/method"
LEGACY = ROOT / "docs/experiments/all_runs_20261005.csv"
POINTS = ROOT / "assets/ledger/points_all.csv"
SUMMARY = ROOT / "assets/ledger/runs_all.csv"
HETERO = ROOT / "tools/all_experiments_eval.json"
REGISTRY = ROOT / "assets/registry/runs.csv"

def inspect_legacy_run_directory(run_dir):
    directory = ROOT / run_dir
    if not directory.is_dir():
        return {}
    config_path = directory / "resolved_config.json"
    config = read_json(config_path) if config_path.is_file() else {}
    completion_path = next((directory / name for name in ("completion.json", "complete.json") if (directory / name).is_file()), None)
    completion = read_json(completion_path) if completion_path else {}
    logs = [directory / name for name in ("train.jsonl", "train.log", "log.txt", "training.log") if (directory / name).is_file()]
    log_tail = "\n".join(path.read_text(encoding="utf-8", errors="replace")[-120000:] for path in logs)
    steps = re.findall(r"(?:step=|step\s+)(\d+)", log_tail, flags=re.IGNORECASE)
    checkpoint_dir = directory / "checkpoints"
    markers = sorted(checkpoint_dir.glob("*.pt.done")) if checkpoint_dir.is_dir() else []
    marker = json.loads(markers[-1].read_text(encoding="utf-8")) if markers and markers[-1].stat().st_size else {}
    failed = any(token in log_tail.lower() for token in ("traceback (most recent call last)", "error during training loop", "runtimeerror:"))
    smoke = any(token in run_dir.lower() for token in ("smoke", "probe", "bench", "preflight"))
    return {"directory":directory, "config":config, "completion":completion, "completion_path":completion_path,
            "logs":logs, "last_step":int(steps[-1]) if steps else "", "marker":marker, "failed":failed, "smoke":smoke}


def build_legacy(config_by_instance):
    items = load_csv(LEGACY)
    runs, links = [], []
    groups = {}
    for item in items:
        canonical = f"legacy:{item['run_id']}"
        groups.setdefault(canonical, []).append(item)
    canonical_by_registration = {}
    registration_row = {item["run_id"]: i for i, item in enumerate(items, 2)}
    for run_id, records in groups.items():
        item = records[0]
        instance = parse_time(item["run_dir"].replace("/assets_results/", "/"))
        runtime = inspect_legacy_run_directory(item["run_dir"])
        eval_count = max(int(x["n_eval"] or 0) for x in records)
        checkpoint_count = max(int(x["ckpt_n"] or 0) for x in records)
        if runtime.get("completion"):
            stopped=runtime["completion"].get("stopped",True)
            status="ABORTED" if stopped else "PARTIAL"
            reason=f"{rel(runtime['completion_path'])} records stopped={stopped}; this legacy entry lacks a separately identity-bound mandatory evaluation marker"
        elif runtime.get("failed"):
            status="FAILED"
            reason=f"log in {rel(runtime['logs'][-1])} contains an execution error; no completion record is present"
        elif runtime.get("smoke"):
            status="SMOKE_PROFILE"
            reason="run path names a smoke/probe/bench/preflight diagnostic, not a quality-training arm"
        elif checkpoint_count > 0 or eval_count > 0:
            status="PARTIAL"
            reason=f"legacy index reports ckpt_count={checkpoint_count}, eval_count={eval_count}; no terminal completion marker"
        else:
            status="UNKNOWN"
            reason="legacy index has no terminal metrics/checkpoint evidence and no local runtime folder"
        cfg_path = item["cfg_path"].replace("\\", "/")
        exact_cfg = ROOT / cfg_path
        cfg = json.loads(exact_cfg.read_text(encoding="utf-8")) if exact_cfg.is_file() else runtime.get("config", {}) or config_by_instance.get(instance, {})
        model = item["model"] or cfg.get("model") or cfg.get("architecture") or "UNKNOWN: no linked model field"
        conditioning = {k:v for k,v in cfg.items() if any(t in k for t in ("condition", "cond", "glyph", "skel", "callig", "writer", "script", "char"))}
        batch = item["global_batch_size"] or cfg.get("global_batch_size") or cfg.get("batch") or "UNKNOWN"
        micro = cfg.get("microbatch", "UNKNOWN")
        seed = cfg["global_seed"] if "global_seed" in cfg else cfg["seed"] if "seed" in cfg else "UNKNOWN: no linked seed field"
        lr = item["lr"] or cfg.get("lr") or cfg.get("learning_rate") or "UNKNOWN"
        schedule = cfg.get("lr_schedule") or cfg.get("lr_scheduler") or "UNKNOWN"
        parent = cfg.get("resume_full") or cfg.get("pretrained") or cfg.get("initialize_from") or cfg.get("resume") or "UNKNOWN"
        data = item["train_csv"] or cfg.get("data_csv") or cfg.get("train_csv") or cfg.get("csv") or "UNKNOWN"
        vae = cfg.get("vae_path") or cfg.get("vae") or "UNKNOWN"
        optimizer = cfg.get("optimizer", "UNKNOWN")
        precision = cfg.get("precision") or cfg.get("amp_dtype") or cfg.get("mixed_precision") or "UNKNOWN"
        runtime_step=runtime.get("completion",{}).get("step") or runtime.get("last_step") or item["ckpt_last"] or "UNKNOWN: no actual step source"
        marker=runtime.get("marker",{})
        eval_metrics={key:item[key] for key in ("best_ssim","last_ssim","last_lpips","last_ink_iou","last_skel_iou","last_frag","last_hole") if item.get(key)}
        runtime_step=runtime.get("completion",{}).get("step") or runtime.get("last_step") or item["ckpt_last"] or "UNKNOWN: no actual-step source"
        marker=runtime.get("marker",{})
        metric_values={key:item[key] for key in ("best_ssim","last_ssim","last_lpips","last_ink_iou","last_skel_iou","last_frag","last_hole") if item.get(key)}
        run = make_run(
            run_id, item["experiment_name"] or item["run_dir"], item["experiment_name"],
            "legacy_run_instance" if instance else "legacy_run_id_unresolved_instance", status, reason,
            date_actual=instance[:8] if instance else "UNKNOWN: registration has no parseable instance timestamp",
            model=model, parameters=cfg.get("parameter_count") or cfg.get("num_parameters") or "UNKNOWN: no per-run parameter audit linked",
            parent_checkpoint=parent, data_version=data, vae_contract=vae,
            conditioning=json.dumps(conditioning, ensure_ascii=False, sort_keys=True) if conditioning else "UNKNOWN: no linked condition fields",
            objective=cfg.get("diffusion_type") or cfg.get("objective") or "UNKNOWN",
            optimizer=optimizer, learning_rate_and_schedule=f"lr={lr}; schedule={schedule}",
            batch_global_micro=f"global={batch}; micro={micro}", precision=precision,
            ema=item["ema_decay"] or "UNKNOWN: legacy registration value only",
            seed=seed,
            steps_planned=item["max_steps"] or "UNKNOWN",
            steps_actual=runtime_step,
            evaluation_protocol=item["eval_protocol"] or "UNKNOWN: registry labels protocol unknown",
            evaluation_metrics=json.dumps(eval_metrics,sort_keys=True) if eval_metrics else "UNKNOWN: legacy row did not extract metrics",
            checkpoint_sha256=marker.get("sha256","UNKNOWN: local marker absent"), checkpoint=marker.get("checkpoint", "UNKNOWN: local checkpoint marker absent"),
            evidence_grade="E1/E2" if runtime.get("completion_path") or runtime.get("logs") else "E5",
            evidence_paths=f"{rel(LEGACY)} source_rows={','.join(x['run_id'] for x in records)}; config_ref={item['cfg_path']}; runtime_dir={'present' if runtime else 'absent'}; logs={','.join(rel(x) for x in runtime.get('logs',[])) or 'none'}; completion={rel(runtime['completion_path']) if runtime.get('completion_path') else 'none'}; checkpoint_count={checkpoint_count}; eval_count={eval_count}",
            conclusion="Kept as historical run-instance registration; status cannot be upgraded without terminal completion evidence.",
            limitations="Legacy checkpoint/evaluation counts are summaries only; no completion marker/checkpoint hash is attached here."
        )
        runs.append(run)
        for record in records:
            i = registration_row[record["run_id"]]
            canonical_by_registration[record["run_id"]] = run_id
            record_instance = parse_time(record["run_dir"])
            links.append(source_link("legacy_registration", record["run_id"], rel(LEGACY), i, run_id,
                                     "exact unique run_id; preserve run_dir alias and timestamp" if instance else "exact unique run_id; instance timestamp unavailable",
                                     "high", "Timestamp-named rescue copies exist elsewhere; rows remain separate until checkpoint/config SHA equality proves a duplicate." if instance and len(records)==1 else ""))
    by_normalized_path = defaultdict(list)
    for item in items:
        by_normalized_path[item["run_dir"].replace("/assets_results/", "/")].append(item)
    for normalized_path, duplicates in by_normalized_path.items():
        if len(duplicates)<2:
            continue
        aliases=[canonical_by_registration[x["run_id"]] for x in duplicates]
        links.append(source_link("duplicate_path_candidate", normalized_path, rel(LEGACY),
                                 ";".join(str(registration_row[x["run_id"]]) for x in duplicates), "",
                                 "same path after /assets_results/ prefix normalization", "unresolved",
                                 f"Possible rescue-copy aliases; distinct legacy run_id values kept separate pending config/checkpoint hash equality: {','.join(aliases)}"))
    return runs, links


def configs_by_instance():
    groups = {}
    for path in ROOT.rglob("resolved_config.json"):
        if ".git" in path.parts or "_upload" in path.parts or "docs/method" in path.as_posix():
            continue
        instance = parse_time(rel(path))
        if instance:
            groups.setdefault(instance, []).append(path)
    return {key: json.loads(paths[0].read_text(encoding="utf-8")) for key, paths in groups.items() if len(paths) == 1}


def build_eval_observations(run_rows, links):
    points = load_csv(POINTS)
    summaries = load_csv(SUMMARY)
    summary_map = {(row["run_key"], row["run"]): row for row in summaries}
    instance_candidates=defaultdict(list)
    for row in run_rows:
        if row["run_id"].startswith("legacy:") and "unresolved" not in row["run_id"]:
            instance=parse_time(row["run_id"])
            if instance:instance_candidates[instance].append(row)
    run_by_instance={key:value[0] for key,value in instance_candidates.items() if len(value)==1}
    new_instances = {}
    observations = []
    point_groups = {}
    for i, point in enumerate(points, 2):
        instance = point["instance"]
        summary = summary_map.get((point["run_key"], point["run"]), {})
        linked_legacy = run_by_instance.get(instance)
        run_id = linked_legacy["run_id"] if linked_legacy else ""
        if not run_id and instance:
            run_id = f"eval-instance:{instance}"
            if instance not in new_instances:
                summary = summary_map.get((point["run_key"], point["run"]), {})
                new_instances[instance] = make_run(run_id, point["family"], point["run"], "evaluation_instance_unmatched_to_499_registry", "UNKNOWN",
                    "points_all contains a timestamped run instance but no exact matching run_dir row in all_runs_20261005; configuration/timestamp identity remains separate from any later copy.",
                    date_actual=instance[:8], model=summary.get("cfg_model") or "UNKNOWN: no joined run summary",
                    parameters="UNKNOWN: no run-instance parameter record in joined evidence", parent_checkpoint=summary.get("cfg_init_from") or "UNKNOWN",
                    data_version=summary.get("cfg_data_csv") or "UNKNOWN", vae_contract=summary.get("cfg_vae_path") or "UNKNOWN",
                    conditioning="UNKNOWN: summary/config does not identify exact condition mapping",
                    objective=summary.get("cfg_diffusion_type") or "UNKNOWN", learning_rate_and_schedule=f"lr={summary.get('cfg_lr','UNKNOWN')}; schedule={summary.get('cfg_lr_schedule','UNKNOWN')}",
                    batch_global_micro=f"global={summary.get('cfg_global_batch_size','UNKNOWN')}; micro=UNKNOWN",
                    ema=summary.get("cfg_ema_decay") or "UNKNOWN", seed=summary.get("cfg_seed") or "UNKNOWN: blank is not assumed zero",
                    steps_planned=summary.get("cfg_max_steps") or "UNKNOWN", steps_actual="UNKNOWN: eval point step is not terminal training step",
                    evaluation_protocol=point["set"], evaluation_metrics="see linked point observations",
                    evidence_grade="E2", evidence_paths=f"{rel(POINTS)} instance={instance}; summary snapshot={rel(SUMMARY)}",
                    conclusion="A timestamped historical model/evaluation instance exists in the points ledger.",
                    limitations="No exact legacy registration join, run completion, checkpoint SHA or instance-level resolved config has been recovered." )
                run_rows.append(new_instances[instance])
        key = f"{point['run_key']}::{instance}::{point['set']}::{point['step']}"
        metrics = {m: point[m] for m in ("ssim", "lpips", "ink_ssim", "ink_iou", "skel_iou", "frag", "mse") if point.get(m)}
        observations.append(dict(run_id=run_id or f"unresolved-eval:{instance}:{point['run']}" if instance else f"unresolved-eval:{point['run_key']}:{point['step']}",
                                 source_key=key, source_file=rel(POINTS), source_row=i, protocol=point["set"], step=point["step"], n=point["n"],
                                 metrics_json=json.dumps(metrics, ensure_ascii=False, sort_keys=True), metric_source=point["json"]))
        if key in point_groups:
            continue
        point_groups[key] = point
        if instance and instance in run_by_instance:
            links.append(source_link("historical_metric_point", key, rel(POINTS), i, run_id, "exact instance timestamp in legacy run_dir", "high"))
        elif instance:
            links.append(source_link("historical_metric_point", key, rel(POINTS), i, run_id, "exact timestamp from points_all creates unmatched evaluation-instance identity", "medium", "No matching 2026-10-05 registration row; run identity remains independently unresolved."))
        else:
            why = "Evaluation point has no matching timestamp instance in the 499-row historical registry; retained as an unresolved evaluation family."
            links.append(source_link("historical_metric_point", key, rel(POINTS), i, "", "run_key/run label only; no exact registration instance", "unresolved", why))
    return observations


def build_heterogeneous_evals(links):
    path = ROOT / "tools/all_experiments_eval.json"
    items = read_json(path)
    for i, item in enumerate(items, 1):
        key = f"row:{i}:{item.get('exp','UNKNOWN')}:{item.get('step','UNKNOWN')}"
        links.append(source_link("heterogeneous_eval", key, rel(path), i, "", "no verified checkpoint/run identity key", "unresolved",
                                 "Heterogeneous summary does not provide a globally unique run instance; see experiment label as source text only."))


def build_config_crosswalk(links):
    configs = sorted(path for path in ROOT.rglob("resolved_config.json") if ".git" not in path.parts and "_upload" not in path.parts and "docs/method" not in path.as_posix())
    registrations = load_csv(LEGACY)
    exact_paths = defaultdict(list)
    normalized_rescue_paths = defaultdict(list)
    path_to_run = defaultdict(set)
    for row in registrations:
        normalized_run=row["run_dir"].replace("/assets_results/", "/")
        timestamp=parse_time(normalized_run)
        run_id=f"legacy:{normalized_run}" if normalized_run else f"legacy:unresolved:{row['run_id']}"
        path_to_run[normalized_run].add(run_id)
        if row["cfg_path"]:
            exact_paths[row["cfg_path"].replace("\\", "/")].append(row)
            normalized_rescue_paths[row["cfg_path"].replace("\\", "/").replace("/assets_results/", "/")].append(row)
    for i, path in enumerate(configs, 1):
        source_path = rel(path)
        direct = exact_paths.get(source_path, [])
        normalized = normalized_rescue_paths.get(source_path.replace("/assets_results/", "/"), []) if not direct else []
        matches = direct or normalized
        candidate_paths={row["run_dir"].replace("/assets_results/", "/") for row in matches}
        candidate_ids=set().union(*(path_to_run[path] for path in candidate_paths)) if candidate_paths else set()
        run_id=next(iter(candidate_ids)) if len(candidate_ids)==1 and len(candidate_paths)==1 else ""
        rule = "exact config path and unique run timestamp" if run_id and direct else "rescue-copy normalized exact config path and unique run timestamp" if run_id else "config path not uniquely joined to a registered runtime instance"
        reason = "" if run_id else "Config is retained as a source snapshot; could be a plan, report copy or unregistered instance, and is not promoted to an experiment."
        links.append(source_link("resolved_config_snapshot",f"{source_path}#{sha(path)}",source_path,i,run_id,rule,"high" if run_id else "unresolved",reason))


def build_auxiliary_source_crosswalk(links):
    registry = ROOT / "assets/registry/runs.csv"
    run_rows=load_csv(LEGACY)
    for row_number, item in enumerate(load_csv(REGISTRY), 2):
        candidates=[x for x in run_rows if x["experiment_name"]==item["run"] or x["run_id"].endswith(item["run"])]
        run_id=""
        rule="legacy name only; no unique exact run identity"
        confidence="unresolved"
        if len(candidates)==1:
            instance=parse_time(candidates[0]["run_dir"])
            if instance:
                run_id=f"legacy:{instance}";rule="unique legacy run name and timestamp";confidence="medium"
        links.append(source_link("legacy_model_registry",item["run"],rel(registry),row_number,run_id,rule,confidence,
                                 "Registry keep/archive/ckpt counts do not prove terminal training or evaluation status." if not run_id else "Registry status remains an asset hint, not completion evidence."))
    summaries=ROOT/"assets/ledger/runs_all.csv"
    for row_number,item in enumerate(load_csv(summaries),2):
        candidates=[x for x in run_rows if x["experiment_name"]==item["run"] or x["run_id"].endswith(item["run"])]
        run_id=""
        rule="run_key/name summary only; no unique exact instance"
        confidence="unresolved"
        if len(candidates)==1:
            instance=parse_time(candidates[0]["run_dir"])
            if instance:
                run_id=f"legacy:{instance}";rule="unique legacy summary name and instance timestamp";confidence="medium"
        links.append(source_link("run_summary_snapshot",item["run_key"],rel(summaries),row_number,run_id,rule,confidence,
                                 "Snapshot values retained without promoting summary to completion status." if not run_id else "Run snapshot is secondary evidence and does not prove completion."))
