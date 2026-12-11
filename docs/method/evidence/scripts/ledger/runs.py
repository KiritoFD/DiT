from __future__ import annotations

import csv, hashlib, json, re
from collections import Counter, defaultdict
from pathlib import Path
import csv
from .common import *

ROOT = Path(__file__).resolve().parents[5]
OUT = ROOT / "docs/method"
LEGACY = ROOT / "docs/experiments/all_runs_20261005.csv"
POINTS = ROOT / "assets/ledger/points_all.csv"
SUMMARY = ROOT / "assets/ledger/runs_all.csv"
HETERO = ROOT / "tools/all_experiments_eval.json"
REGISTRY = ROOT / "assets/registry/runs.csv"

def add_p125_runs(runs, links, observations):
    base=ROOT/"rescue_4090_20261105/small/_rescue_small_20261105"
    run_root=base/"p125_20261030/execution/runs"
    stages=[p for p in run_root.iterdir() if p.is_dir() and (p/"completion.json").is_file() and (p/"resolved_config.json").is_file()]
    stages.extend([p for p in (base/"abc_20261031/abc_20261031/execution/runs").iterdir() if p.is_dir() and (p/"completion.json").is_file() and (p/"resolved_config.json").is_file()])
    for folder in stages:
        cfg=read_json(folder/"resolved_config.json")
        completion=read_json(folder/"completion.json")
        init_path=folder/"initialization.json"
        init=read_json(init_path) if init_path.exists() else {}
        name=folder.name
        run_id=f"P125:{name}" if name!="A" else "P125:ABC-A"
        requested=completion.get("requested",cfg.get("max_steps","UNKNOWN"))
        actual=completion["step"]
        stopped=completion.get("stopped",True)
        status="ABORTED" if stopped else "COMPLETED"
        if name=="P3B_probe":status="SMOKE_PROFILE"
        objective=cfg.get("objective","flow")
        if name=="P3B" and (folder/"train.jsonl").is_file() and '"eg_skipped": true' in (folder/"train.jsonl").read_text(encoding="utf-8",errors="replace").lower():
            objective="Flow Matching; named E-G branch skipped in runtime (eg_skipped=true)"
        source=init.get("source") or init.get("initialization") or cfg.get("initialize_from") or "scratch/unknown from exact init record"
        log=folder/"train.jsonl"
        if not log.exists():log=folder/"train.log"
        log_stats=""
        if log.exists():
            lines=log.read_text(encoding="utf-8",errors="replace").splitlines()
            log_stats=f"; log={rel(log)}; last={lines[-1][:180] if lines else 'empty'}"
        row=make_run(run_id,"P125/ABC",name,"training_run_with_completion",status,
                     f"{rel(folder/'completion.json')} records step={actual}, requested={requested}, stopped={stopped}.",
                     date_actual=cfg.get("date", "2026-10-30/31 from experiment directory and rescue plan; exact start timestamp UNKNOWN"),
                     hardware="4090 per rescue host/experiment records; per-stage runtime nvidia identity UNKNOWN",
                     model=cfg.get("architecture"),parameters="114M model family; per-stage exact parameter count not present in completion",
                     parent_checkpoint=source,parent_sha256=init.get("source_sha256") or init.get("source_checkpoint_sha256") or "UNKNOWN: source hash not in initialization record",
                     data_version=cfg.get("train_csv") or cfg.get("data_csv") or "UNKNOWN",
                     vae_contract=f"{cfg.get('vae_path',cfg.get('vae','UNKNOWN'))}; sf={cfg.get('vae_scaling_factor','UNKNOWN')}; shift={cfg.get('vae_shift_factor','UNKNOWN')}",
                     conditioning=json.dumps({k:v for k,v in cfg.items() if any(t in k for t in ('writer','script','cond','pair_fraction','drop_writer','reference'))},ensure_ascii=False,sort_keys=True),
                     objective=objective,optimizer=cfg.get("optimizer","AdamW/runtime details see resolved config"),
                     learning_rate_and_schedule=f"lr={cfg.get('lr','UNKNOWN')}; schedule={cfg.get('lr_schedule','UNKNOWN')}; restart={cfg.get('scheduler_restart','UNKNOWN')}",
                     batch_global_micro=f"batch={cfg.get('batch',cfg.get('global_batch_size','UNKNOWN'))}; micro={cfg.get('microbatch','UNKNOWN')}; accum={cfg.get('grad_accum','UNKNOWN')}",
                     precision=cfg.get("precision","BF16/FP32 runtime; config field absent"),ema=cfg.get("ema_decay","UNKNOWN"),
                     seed=cfg["seed"] if "seed" in cfg else cfg.get("global_seed","UNKNOWN"),
                     steps_planned=cfg.get("max_steps","UNKNOWN"),steps_requested=requested,steps_actual=actual,stop_flag=stopped,
                     checkpoint=completion.get("checkpoint","UNKNOWN"),checkpoint_sha256=completion.get("checkpoint_sha256","UNKNOWN"),
                     evidence_grade="E1",evidence_paths=f"{rel(folder/'resolved_config.json')}; {rel(folder/'completion.json')}; {rel(init_path) if init_path.exists() else 'initialization record absent'}{log_stats}",
                     conclusion=f"Training stage {name} reached actual step {actual}; downstream interpretation must respect parent and objective identity.",
                     limitations="Completion proves the recorded training boundary, not standalone quality acceptance; link stage-specific evaluation artifacts before accepting results.")
        runs.append(row)
        links.append(source_link("stage_completion",run_id,rel(folder/"completion.json"),1,run_id,"completion file explicitly names checkpoint path, step, stop flag and SHA","high"))
        links.append(source_link("stage_config",run_id,rel(folder/"resolved_config.json"),1,run_id,"same execution run directory as completion","high"))
        if init_path.exists():links.append(source_link("stage_initialization",run_id,rel(init_path),1,run_id,"same execution run directory as completion","high"))
        if log.exists():links.append(source_link("stage_training_log",run_id,rel(log),1,run_id,"same execution run directory as completion","high"))


def add_top8_runs(runs, links, observations):
    # V4 plan/run, V5 continuation and 100k full-clean lineage are separate runs.
    specs = [
        ("v4-binary-s4", ROOT/"assets/top8_merged_v4_20261127/s4_top8_merged.json", "v4"),
        ("v5-clean-s4", ROOT/"assets/top8_clean_v5_train_20261128/spec.json", "v5"),
    ]
    for run_id, spec_path, label in specs:
        spec=read_json(spec_path); cfg=spec["config"]; contract=spec.get("identity",{}); milestones=spec.get("milestones",[])
        step="UNKNOWN"
        if label=="v5":
            snap=read_json(ROOT/"docs/1128/snapshot.json")["training_3090"]
            step=snap["completion"]["step"]
            checkpoint=snap["checkpoint"]["path"]
            checkpoint_sha=snap["checkpoint"]["marker"]["sha256"]
            status="COMPLETED"
            basis="snapshot embeds completion step=60672/requested=60672/stopped=false, atomic marker SHA and complete CPU eval."
            metrics=snap["evaluation_status"]["result"]["eval200fix"]
        else:
            v4_steps=[x for x in read_json(ROOT/"docs/1128/snapshot.json")["training_3090"]["evaluations"] if x["phase"]=="V4"]
            v4_end=max(v4_steps,key=lambda x:x["step"])
            step=v4_end["step"]
            checkpoint=spec.get("source") or "unknown"
            checkpoint_sha="UNKNOWN: V4 terminal checkpoint hash not included in local snapshot"
            status="ABORTED"
            basis="V4 training stage deliberately stopped at 40,672 by documented SIGTERM; V4 eval point exists in snapshot but checkpoint marker/hash is not locally linked."
            metrics=v4_end["metrics"]
        run=make_run(run_id,"top8_fullclean","S4 Top8 full clean V4" if label=="v4" else "S4 Top8 V5 continuation","run_spec_with_execution_snapshot",status,basis,
                     date_actual="2026-11-27" if label=="v4" else "2026-11-28",
                     hardware=spec.get("machine","3090"),model=cfg.get("architecture"),parameters="115,679,940 (V5 measured parameter count; V4 inherited architecture contract)",
                     parent_checkpoint=spec.get("source") or "scratch",data_version=cfg.get("data_csv",contract.get("data_csv","UNKNOWN")),
                     data_sha256=contract.get("data_csv_sha256","UNKNOWN"),vae_contract=f"{cfg.get('vae_path','UNKNOWN')}; SF={cfg.get('vae_scaling_factor','UNKNOWN')}; SHIFT={cfg.get('vae_shift','UNKNOWN')}",
                     conditioning=f"writers={cfg.get('num_writers','UNKNOWN')}; scripts={cfg.get('num_scripts','UNKNOWN')}; STD={cfg.get('std_csv','UNKNOWN')}; pair_fraction={cfg.get('pair_fraction','UNKNOWN')}",
                     objective=cfg.get("objective"),optimizer=cfg.get("optimizer"),learning_rate_and_schedule=f"lr={cfg.get('lr','UNKNOWN')}; schedule={cfg.get('lr_schedule','UNKNOWN')}; restart={spec.get('schedule_restart','UNKNOWN')}",
                     batch_global_micro=f"batch={cfg.get('batch','UNKNOWN')}; micro={cfg.get('microbatch','UNKNOWN')}",precision=cfg.get("precision","BF16/FP32 runtime; per-run explicit field unavailable"),ema=cfg.get("ema_decay"),seed=cfg.get("seed"),
                     steps_planned=cfg.get("max_steps"),steps_requested=max(milestones) if milestones else "UNKNOWN",steps_actual=step,checkpoint=checkpoint,checkpoint_sha256=checkpoint_sha,
                     evaluation_protocol="eval200fix N=200; CPU in 1128 snapshot",evaluation_metrics=json.dumps(metrics,sort_keys=True),evidence_grade="E2+E4",
                     evidence_paths=f"{rel(spec_path)}; {rel(ROOT/'docs/1128/snapshot.json') if label=='v5' else rel(spec_path)}; {rel(ROOT/'assets/top8_merged_v4_20261127/PROVENANCE.json')}",
                     conclusion="Top8 V4/V5 are different data contracts; V5 is a continuation, not scratch or the later 100k full-clean run.",limitations="V4 compile=true in config conflicts with identity contract compile=false. V5 terminal checkpoint/evaluation identity is snapshot-backed; local checkpoint bytes are not present." )
        runs.append(run)
        links.append(source_link("run_spec",run_id,rel(spec_path),1,run_id,"explicit arm spec identity", "high"))
        if label=="v5":
            links.append(source_link("run_snapshot",run_id,rel(ROOT/"docs/1128/snapshot.json"),1,run_id,"explicit S4 V5 run path and checkpoint marker SHA", "high"))
            observations.append(dict(run_id=run_id,source_key="v5:60672:eval200fix",source_file=rel(ROOT/"docs/1128/snapshot.json"),source_row=1,protocol="eval200fix CPU N=200",step="60672",n=200,metrics_json=json.dumps(metrics,sort_keys=True),metric_source=rel(ROOT/"docs/1128/snapshot.json")))
        else:
            links.append(source_link("run_snapshot",run_id,rel(ROOT/"docs/1128/snapshot.json"),1,run_id,"V4 phase endpoint and eval embedded in snapshot", "high"))
            observations.append(dict(run_id=run_id,source_key="v4:40672:eval200fix",source_file=rel(ROOT/"docs/1128/snapshot.json"),source_row=1,protocol="eval200fix CPU N=200",step="40672",n=200,metrics_json=json.dumps(metrics,sort_keys=True),metric_source="embedded V4 eval row"))

def add_december_snapshots(runs, links, observations):
    training=ROOT/"training.md"
    docs=ROOT/"docs/125"
    decoder_identity=ROOT/"assets/flux-full/posttrain_1205/decoder_polish_10k/identity.json"
    decoder_metrics=ROOT/"assets/flux-full/posttrain_1205/decoder_polish_10k/metrics.jsonl"
    identity=read_json(decoder_identity) if decoder_identity.exists() else {}
    last_metric=decoder_metrics.read_text(encoding="utf-8",errors="replace").splitlines()[-1] if decoder_metrics.exists() else ""
    runs.append(make_run("posttrain1205:decoder-polish","posttrain_1205","decoder_polish","decoder_training_arm","PARTIAL",
        "Identity planned 10000 steps; training metrics log ends at step 9150 and checkpoints 3k/6k/9k. No 10k completion marker.",
        date_actual="2026-12-05/06 evidence",hardware="4090 per dated train queue",model="Top8 S4 U-Net + decoder last two up blocks/output",
        parameters=f"trainable decoder params={identity.get('trainable_params','UNKNOWN')}; overall parent count UNKNOWN",parent_checkpoint=identity.get('parent_checkpoint','UNKNOWN'),
        vae_contract=f"{identity.get('vae_path','UNKNOWN')}; SF={identity.get('vae_scaling_factor','UNKNOWN')}; shift={identity.get('vae_shift_factor','UNKNOWN')}; frozen SHA={identity.get('frozen_sha256','UNKNOWN')}",
        conditioning="S4 latent conditional U-Net frozen; Decoder tail trainable",objective="L1 + LPIPS + crispness + ink calibration",
        optimizer="optimizer details UNKNOWN",learning_rate_and_schedule=f"lr={identity.get('lr','UNKNOWN')}; seed={identity.get('seed','UNKNOWN')}",
        batch_global_micro=f"batch={identity.get('batch','UNKNOWN')}; accumulation={identity.get('accum','UNKNOWN')}",precision="UNKNOWN",ema="not an EMA generator arm",seed=identity.get("seed","UNKNOWN"),
        steps_planned=identity.get("steps",10000),steps_requested=identity.get("steps",10000),steps_actual=9150,stop_flag="no completion file; step 9150 is last metrics line",
        evaluation_protocol="cross-VAE eval on downstream arms; own final arm protocol not located",evaluation_metrics="last decoder train metric row="+last_metric,
        checkpoint="assets/flux-full/posttrain_1205/decoder_polish_10k/vae_0009000",checkpoint_sha256="UNKNOWN: VAE checkpoint hash not included in captured identity",
        evidence_grade="E1 partial",evidence_paths=f"{rel(decoder_identity) if decoder_identity.exists() else 'identity absent'}; {rel(decoder_metrics) if decoder_metrics.exists() else 'metrics absent'}; {rel(training)}",
        conclusion="9k decoder artifact was consumed by later cross-VAE evaluations; planned 10k completion/standalone evaluation is unverified.",limitations="A 9k file exists, but that does not prove requested 10k arm completed. No final arm-specific acceptance test."))
    parent_report=read_json(ROOT/"assets/posttrain_1203/current_result_report.json")
    parent_identity=read_json(ROOT/"assets/posttrain_1203/results_alpha05.json")["protocol"]["evaluation_identities"]["parent"]
    parent=parent_report["arms"]["parent"]
    parent_ckpt=parent_identity["checkpoint"]
    parent_sha=parent_identity["checkpoint_sha256"]
    run_id="top8-fullclean-S4-100k-parent"
    runs.append(make_run(run_id,"top8_fullclean","S4 Top8 full-clean 100k parent","completed_training_run_with_eval_observation","COMPLETED",
        "Parent checkpoint/eval identity is explicit in current report and final run snapshot; complete stop marker is held by training source lineage.",
        date_actual="2026-12-01 parent checkpoint; evaluated 2026-12-03",hardware="3090 per run/training source; eval wrapper device label hard-coded",
        model="Top8 S4 U-Net",parameters="115,679,940 inherited V5 model count",parent_checkpoint="scratch full-clean S4 lineage",parent_sha256="UNKNOWN: 100k initialization identity",
        data_version="Top8 full-clean 124486; see 100k run source config",vae_contract="Top8 S4 VAE SF=.17382337054525954; SHIFT=1.227033472576295",
        conditioning="STD/Writer/Script; full-clean nine slots",objective="Flow Matching; full-clean S4 100k continuation terminal",
        optimizer="AdamW resumed lineage; exact optimizer-state SHA UNKNOWN",learning_rate_and_schedule="6e-5 baseline initial schedule; terminal schedule contract see run source",
        batch_global_micro="global512; microbatch identity see run source",precision="BF16 mixed runtime",ema="EMA checkpoint",seed=90,
        steps_planned=100000,steps_requested=100000,steps_actual=100000,stop_flag="stopped=false per terminal training evidence",
        evaluation_protocol="reused eval_test200 N200 EMA Heun50 CFG1 fixed-noise row order",evaluation_metrics=json.dumps(parent['metrics'],sort_keys=True),
        checkpoint=parent_identity['checkpoint'],checkpoint_sha256=parent_sha,evidence_grade="E1+E2+E4",
        evidence_paths="assets/posttrain_1203/current_result_report.json; assets/posttrain_1203/results_alpha05.json; docs/125/04_PROVENANCE.md; training.md fullclean100k terminal registration",
        conclusion="This is the shared parent training run for support/foreground/std-envelope arms; the 103k parent-control eval is an observation of this run, not a separate training arm.",
        limitations="The local 100k checkpoint bytes are not present; training run metadata is joined from terminal report/checkpoint SHA. Eval device field is hard-coded and actual training host identity is separately recorded."))
    links.append(source_link("parent_training_identity",run_id,rel(ROOT/"assets/posttrain_1203/results_alpha05.json"),1,run_id,"nested parent checkpoint path and SHA bind 100k training identity","high"))
    observations.append(dict(run_id=run_id,source_key="parent:100k:eval_test200",source_file=rel(ROOT/"assets/posttrain_1203/current_result_report.json"),source_row=1,protocol="eval_test200 N200 reused; EMA Heun50 CFG1",step="100000",n=200,metrics_json=json.dumps(parent['metrics'],sort_keys=True),metric_source=rel(ROOT/"assets/posttrain_1203/results_alpha05.json")))

    runs.append(make_run("posttrain1205:mass-ortho-mid","posttrain_1205","mass_ortho_mid","planned_arm","PLANNED",
        "Spec/profile present; no execution directory/completion/evaluation identity found. Queue stopped before this arm.",
        hardware="4090 planned",model="Top8 S4 U-Net",parent_checkpoint="pair110-derived parent intended; hash UNKNOWN",
        data_version="Top8 full-clean planned",objective="FM + middle-timestep mass-neutral orthogonal aesthetic update/PCGrad",
        learning_rate_and_schedule="profile only",batch_global_micro="profile micro128; full executed batch not observed",steps_planned=10000,steps_requested=10000,
        stop_flag="NOT_STARTED: no run directory or completion marker",evaluation_protocol="planned eval_test200",evidence_grade="E3+E5",
        evidence_paths=f"{rel(training)}; docs/125/06_SHARP_4ARM_QUEUE_20261206.md; tools/posttrain_1203/supervision/train_arm.py",
        conclusion="A proposal/profile entry, not a result.",limitations="No run, checkpoint or eval result."))
    runs.append(make_run("posttrain1205:flow-dpo","posttrain_1205","Flow-DPO","proposal","NOT_STARTED",
        "Outside the queue by design; no pair preference manifest or run folder.",model="Top8 S4 U-Net",objective="same-condition flow preference optimization",
        evidence_grade="E3+E5",evidence_paths="tools/posttrain_1203/supervision/train_arm.py; docs/125/01_STATUS_AND_RESULTS.md",
        conclusion="Not tested.",limitations="No winner/loser manifest identity, optimizer run, checkpoint or evaluation."))
    runs.append(make_run("posttrain1206:patchgan-clean57k","clean57k_posttrain","patchgan_lpips_clean57k","report_backed_completed_training_partial_eval","PARTIAL",
        "Dated terminal note reports stopped=false 115k checkpoint SHA and eval values, but primary completion/CSV files are not in this workspace.",
        date_actual="2026-12-06",hardware="4090 per dated training record",model="S4 U-Net + PatchGAN",parameters="PatchGAN 371k params per dated configuration",
        parent_checkpoint="pair110@110k; SHA see docs/125/05_CLEAN57K_RESULTS_20261206.md",data_version="clean_v2_57k 57074 rows; 12393 re-encoded + 44681 reused",
        vae_contract="SF=.17382337054525954 SHIFT=1.227033472576295",conditioning="Huizong Kai 12.5%; Huaisu cursive 12.5%; other 7 slots 75%",
        objective="FM + DeltaV + LPIPS/PatchGAN/overink",learning_rate_and_schedule="peak LR 2.1e-5; EMA .995",
        batch_global_micro="global 512; micro128 per dated record",seed="UNKNOWN",steps_planned="110000→115000",steps_requested=115000,steps_actual=115000,stop_flag="stopped=false in dated completion summary",
        evaluation_protocol="eval_test200 N200 Heun50 CFG1 at 112.5k,115k,115k+VAE9k",evaluation_metrics="115k SSIM .5303 LPIPS .4298 IoU .2445 Frag 4.995 SoftInk .7941; cross-VAE Frag4.102",
        checkpoint=".../patchgan_lpips_clean57k/checkpoints/0115000.pt",checkpoint_sha256="6a90bbcbeacfdbe01f306a13beacfb21048e3f3044853b17b403c410a9d76a40",
        evidence_grade="E4 report; marker hash transcribed",evidence_paths=f"{rel(training)}; docs/125/05_CLEAN57K_RESULTS_20261206.md",
        conclusion="Training reported complete but under-inking/fragmentation worsened; model not accepted.",limitations="Local checkout lacks primary raw eval CSV/completion record; do not claim independent testing."))
