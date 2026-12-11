from __future__ import annotations

import json
from pathlib import Path
from .common import *

ROOT = Path(__file__).resolve().parents[5]


def add_foreground_runs(runs, links, observations):
    base=ROOT/"assets/posttrain_1203"
    report=read_json(base/"current_result_report.json")
    identity=read_json(base/"results_alpha05.json")["protocol"]["evaluation_identities"]
    for name,arm in report["arms"].items():
        treatment=name=="treatment"
        if not treatment:
            continue
        ident=identity.get(name,{})
        metrics=arm["metrics"]
        checkpoint=ident.get("checkpoint","UNKNOWN: parent/control identity missing in report snapshot")
        checkpoint_sha=ident.get("checkpoint_sha256","UNKNOWN")
        run_id="foreground-alpha2:100k-103k"
        if not treatment and any(row["run_id"]==run_id for row in runs):
            continue
        runs.append(make_run(run_id,"foreground_FM","alpha2 target weight" if treatment else "matched control; 100k parent checkpoint identity","matched_3k_posttrain_arm" if treatment else "parent checkpoint eval observation","COMPLETED" if treatment else "EVAL_SNAPSHOT",
            "report records treatment 103k checkpoint and three official evals; parent row is checkpoint/eval identity, not a new training run." if treatment else "100k parent checkpoint from separate 100k S4 full-clean run; this arm only carries the parent evaluation identity, not a 0-step posttrain.",
            date_actual="2026-12-03",hardware="3090 per training record; wrapper device field is hard-coded",
            model="S4 Top8 U-Net",parameters="115,679,940 reported for parent architecture",parent_checkpoint=checkpoint,parent_sha256=checkpoint_sha,
            data_version="Top8 full-clean 124486; target-weight cache for alpha2 treatment",vae_contract="SF=.17382337054525954 SHIFT=1.227033472576295",
            conditioning="STD/Writer/Script; fixed full eval_test200 panel",objective="FM with target-derived foreground alpha=2" if treatment else "100k parent control checkpoint; no incremental training in this row",
            optimizer="AdamW state restored",learning_rate_and_schedule="matched continuation 3k; restart details in source config",
            batch_global_micro="B512; micro per runtime config",precision="BF16/FP32 runtime; details in source config",ema="EMA eval",seed="single lineage; explicit seed value UNKNOWN",
            steps_planned="100k→103k",steps_requested=103000,steps_actual=103000,stop_flag="stopped=false per report",
            evaluation_protocol="eval_test200 N=200 fixed row/noise, EMA Heun50 CFG1; reused dev panel",evaluation_metrics=json.dumps(metrics,sort_keys=True),
            checkpoint=checkpoint,checkpoint_sha256=checkpoint_sha,evidence_grade="E1+E2",evidence_paths=f"{rel(base/'current_result_report.json')}; {rel(base/'results_alpha05.json')}; {rel(base/'alpha05_spec.json')}; {rel(base/'alpha05_eval_complete.json')}",
            conclusion="Alpha2 raises Ink-IoU/soft-ink while lowering SSIM and LPIPS; candidate was not accepted." if treatment else "Parent anchor result reused for matched alpha2/control comparison; training identity belongs to S4 100k run.",
            limitations="Single seed and reused development panel; wrapper device metadata is known incorrect."))
        links.append(source_link("posttrain_eval_identity",run_id,rel(base/"results_alpha05.json"),1,run_id,"checkpoint/source CSV SHA are in nested evaluation identities","high"))
        observations.append(dict(run_id=run_id,source_key=f"{name}:eval_test200",source_file=rel(base/"current_result_report.json"),source_row=1,
            protocol="eval_test200 N=200 reused; Heun50 CFG1",step=str(arm["step"]),n=200,metrics_json=json.dumps(metrics,sort_keys=True),metric_source=rel(base/"current_result_report.json")))


def add_latest_posttrain_runs(runs, links, observations):
    path=ROOT/"docs/method/evidence/latest_posttrain_20261206.json"
    if not path.exists():return
    snapshot=read_json(path)
    contract=snapshot["evaluation_contract"]
    for arm_name,arm in snapshot["runs"].items():
        ident=arm["identity"]
        completion=arm["completion"]
        run_id=f"huizong:{arm_name}-mix50:20261206"
        metrics={step:record["complete"]["metrics"] for step,record in arm["evaluations"].items()}
        qwen_spec=ident["supervision"]
        area=arm_name=="area_matched"
        source_target="area-matched Qwen" if area else "raw topology-closed Qwen"
        limits=("Area-matched targets reduce thinning relative to raw topology targets in Kai9, but values remain behind pair110 on SSIM/LPIPS/Ink-IoU/skeleton; no independent blind preference or second seed." if area else "Topology-reconstruction targets produced much thinner/missing ink on Kai9; no independent test or second seed.")
        runs.append(make_run(run_id,"Huizong targeted posttrain",arm["run"],"training_run_and_3_evaluations","COMPLETED",
            f"Captured remote audit at {snapshot['captured_at']} verifies completion step={completion['step']}, stopped=false, checkpoint SHA and all 3 eval complete/CSV hashes.",
            date_actual="2026-12-06",hardware="4090 from run/queue host; eval wrapper metadata hard-codes 3090_gpu",model="Top8 S4 U-Net local pixel/complete arm",
            parameters="115,679,940 inherited parent model count",parent_checkpoint=ident["resume_checkpoint"],parent_sha256="f3a27082dad814df76f5c2e9f798b7dc3e6f9dc16fc843b3544689198ea00588",
            data_version=f"126466 rows {ident['data_csv']}; source CSV hash not in capture",vae_contract="Top8 S4 SF/SHIFT inherited; candidate latent newly encoded",
            conditioning="Song Huizong/Kai 25% original anchor + 25% {source_target} + 50% other eight slots; pair loss off",
            objective="low-noise local pixel sharp/complete; t=.02-.30; auxiliary pixel+LPIPS",optimizer="AdamW restored with parent state",
            learning_rate_and_schedule=f"lr={qwen_spec['lr']}; warmup={qwen_spec['warmup']}; remaining schedule UNKNOWN",
            batch_global_micro=f"micro={qwen_spec['micro']}; global batch UNKNOWN",precision="runtime mixed precision, exact resolved dtype not in compact capture",
            ema="parent EMA resumed; decay unknown in compact identity",seed="UNKNOWN",steps_planned="110k→115k",steps_requested=completion["requested"],steps_actual=completion["step"],stop_flag=completion["stopped"],
            evaluation_protocol=f"same eval_test200 SHA {contract['csv_sha256']} N={contract['n']}; EMA Heun50 CFG1 fixed row-order noise; wrapper device field hard-coded",
            evaluation_metrics=json.dumps(metrics,ensure_ascii=False,sort_keys=True),checkpoint=completion["checkpoint"],checkpoint_sha256=completion["checkpoint_sha256"],
            evidence_grade="E1+E2",evidence_paths=f"{rel(path)}; resolved_config/identity hashes and completion/eval SHA in capture",
            conclusion="Three same-panel evaluations complete. Kai9 point estimates trade visual ink mass/fragmentation against SSIM/LPIPS and remain behind pair110 on several axes.",limitations=limits+" Metrics come from N=9 reused diagnostic subset; no second seed or blind human evaluation."))
        links.append(source_link("terminal_run_identity",run_id,rel(path),1,run_id,"capture binds run identity, resolved config SHA, completion SHA and checkpoint SHA","high"))
        for step,record in arm["evaluations"].items():
            metrics_step=record["complete"]["metrics"]
            observations.append(dict(run_id=run_id,source_key=f"{arm_name}:{step}",source_file=rel(path),source_row=1,
                protocol=f"eval_test200 n=200 Heun50 CFG1 SHA={contract['csv_sha256']}",step=str(step),n=200,
                metrics_json=json.dumps(metrics_step,sort_keys=True),metric_source=record["complete_path"]))
