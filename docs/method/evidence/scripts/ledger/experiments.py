from __future__ import annotations

import csv
import json
from collections import Counter
from pathlib import Path
from .common import *
from .runs import add_top8_runs

ROOT = Path(__file__).resolve().parents[5]
OUT = ROOT / "docs/method"


def add_new8_run(runs, links, observations):
    root=ROOT/"assets/new8_20261115"
    spec_path=root/"new8_S4_binary.json"
    spec=read_json(spec_path)
    provenance=root/"latents_binary/PROVENANCE.json"
    identity=spec["identity"]
    with (root/"train_binary.csv").open(encoding="utf-8-sig",newline="") as handle:
        rows=list(csv.DictReader(handle))
    chars={r["character"] for r in rows if r.get("character")}
    slots={(r.get("calligrapher"),r.get("script")) for r in rows}
    cells=Counter((r.get("calligrapher"),r.get("script"),r.get("character")) for r in rows)
    report=ROOT/"docs/method/research/results.md"
    cfg=spec["config"]
    run_id="new8:S4-binary-scratch:20261115"
    runs.append(make_run(run_id,"new8_binary","new8_S4_binary","checkpoint_eval_run","PARTIAL",
        "Report records training stopped at 32564; official endpoint images evaluated at base20k and base30k; no local terminal completion file.",
        date_actual="2026-11-15",hardware="96 alias; model training node identity based on historical report, dual GPU eval status not assumed",
        model=cfg["architecture"],parameters="UNKNOWN: no local exact parameter tally",
        parent_checkpoint="scratch",data_version=f"{len(rows)} rows; {len(chars)} characters; {len(slots)} writer-script slots; {len(cells)} exact cells; {sum(n==1 for n in cells.values())} singletons; CSV SHA {identity['train_csv_sha256']}",
        vae_contract=f"posterior.mode; SF={cfg['vae_scaling_factor']}; SHIFT={cfg['vae_shift_factor']}; {rel(provenance)}",
        conditioning="8 writers; 3 scripts; 15 observed writer-script pairs; R2 LocalCNN × I1 Spatial AdaGN",
        objective=cfg["objective"],optimizer="AdamW per binary recipe",
        learning_rate_and_schedule=f"LR={cfg['lr']}; cosine to {cfg['min_lr_ratio']}×; warmup={cfg['warmup']}",
        batch_global_micro=f"global={cfg['batch']}; micro={cfg['microbatch']}",precision="mixed precision exact autocast field unavailable",
        ema=cfg["ema_decay"],seed=cfg["seed"],steps_planned=cfg["max_steps"],steps_requested=50000,steps_actual="32564 report only",
        evaluation_protocol="legacy test200; report identifies base20k/base30k endpoints",evaluation_metrics="base20k SSIM=.552783 LPIPS=.383775 OCR=.5249; base30k SSIM=.553895 LPIPS=.384704 OCR=.5193",
        checkpoint="UNKNOWN: 32,564 terminal checkpoint path not locally identified",checkpoint_sha256="UNKNOWN",
        evidence_grade="E2+E4",evidence_paths=f"{rel(spec_path)}; {rel(provenance)}; {rel(report)}; {rel(root/'summary.json')}",
        conclusion="Binary S4 is a 15-slot scratch lineage distinct from the nine-slot full-clean family; historical evaluation tradeoffs and their evidence bounds are synthesized in method/research/results.md.",
        limitations="Training terminal step from dated report; exact terminal checkpoint SHA/completion absent. 20k/30k eval checkpoints do not establish final training hash."))
    links.extend([
        source_link("run_spec",run_id,rel(spec_path),1,run_id,"exact arm + scratch identity in resolved spec","high"),
        source_link("dataset_csv_identity",run_id,rel(root/"train_binary.csv"),"file SHA in identity",run_id,"explicit train CSV SHA and direct count","high"),
        source_link("latent_provenance",run_id,rel(provenance),1,run_id,"PROVENANCE binds binary CSV and VAE contract","high"),
    ])
    eval_root=root/"eval_runs"
    for name in ("new8_0020000_seen","new8_0020000_unseen","new8_0030000_seen","new8_0030000_unseen"):
        path=eval_root/name/"eval.json"
        if not path.exists():
            continue
        item=read_json(path)
        protocol=item.get("protocol",name)
        metric=item.get("summary",item.get("metrics",item))
        step="20000" if "20000" in name else "30000"
        observations.append(dict(run_id=run_id,source_key=name,source_file=rel(path),source_row=1,protocol=str(protocol),step=step,n=item.get("n","UNKNOWN"),metrics_json=json.dumps(metric,ensure_ascii=False,sort_keys=True),metric_source=rel(path)))


def add_matrix64(runs, links, observations):
    raw=ROOT/"docs/1028/raw"
    poster_root=ROOT/"ANALYSIS/style_repr_injection_matrix_20261026/progress_posters_20261028"
    s_map={
        "S0":"R0 Writer Vector × I0 Global AdaGN",
        "S1":"R0 Writer Vector × I1 Spatial AdaGN",
        "S2":"R0 Writer Vector × I2 Cross-Attention",
        "S3":"R1 Multi-Token × I2 Cross-Attention",
        "S4":"R2 LocalCNN(Writer×STD) × I1 Spatial AdaGN",
        "S5":"R3 × I3 formal mapping; historical reports conflict on alias",
        "S6":"R0 Writer Vector × I3 DynamicConv",
        "S7":"R1 Multi-Token × I3 DynamicConv",
    }
    for arm in [f"S{i}" for i in range(8)]+[f"J{i}" for i in range(4)]:
        result=raw/arm/"result.json"
        if not result.exists():
            links.append(source_link("matrix_arm_name",arm,"docs/1028/README.md","planned/queue row","","arm label only; no raw result locally","unresolved","No local result JSON; do not register a completed run."))
            continue
        metrics=read_json(result)
        batch=raw/arm/"batch.csv"
        run_id=f"matrix64:{arm}:20261028-report-snapshot"
        s_arm=arm.startswith("S")
        config_file=ROOT/"ANALYSIS/style_repr_injection_matrix_20261026/measurements/plan/4090.json" if arm in {"S0","S4","S6"} else ROOT/"ANALYSIS/style_repr_injection_matrix_20261026/measurements/plan/48.json"
        config=read_json(config_file) if config_file.exists() else {}
        contract=config.get("contract",{})
        mapping=s_map.get(arm,"Joint Decoder objective; see J spec mapping in docs/1028")
        run=make_run(run_id,"Top10_matrix64_S" if s_arm else "Top10_matrix64_J",arm,"evaluation_snapshot_no_local_checkpoint_identity","PARTIAL",
            "Raw result and paired batch exist; no per-run local training completion, identity or checkpoint SHA in the copied matrix evidence.",
            date_actual="2026-10-28 snapshot",hardware="S0/S4/S6=4090; S1/S2/S3/S5/S7,J0-J3=48 per raw index/report",
            model="latent CNN U-Net",parameters="114,011,012 base per capacity probe; exact per-arm parameter totals unknown",
            parent_checkpoint="scratch per formal matrix plan",data_version=f"Top10 training CSV SHA {contract.get('train_csv_sha256','UNKNOWN')}",
            vae_contract="SD VAE latent contract per matrix recipe; per-arm local shard SHA absent",conditioning=mapping,
            objective="FM; J objective variants per matrix spec",optimizer="AdamW per matrix runtime",
            learning_rate_and_schedule="per arm spec missing in local result bundle",batch_global_micro=f"global={contract.get('global_batch','UNKNOWN')}; micro=arm-specific runtime unknown",
            precision="FP32 accumulation/BF16 policy per runner, arm-local record absent",ema="EMA evaluation; exact decay absent",
            seed=contract.get("seed","UNKNOWN"),steps_planned=50000 if s_arm else 12000,steps_requested=50000 if s_arm else 5000,
            steps_actual=50000 if s_arm else 5000,stop_flag="UNKNOWN: no completion.json in raw bundle",
            evaluation_protocol="Top10 val100, N=100" if s_arm else "heldout187, N=187",
            evaluation_metrics=json.dumps({k:metrics[k] for k in ("ssim","lpips","ink_iou","skel_iou","frag","n") if k in metrics},sort_keys=True),
            evidence_grade="E2+E4",evidence_paths=f"{rel(result)}; {rel(batch)}; {rel(poster_root/(arm+'.png')) if (poster_root/(arm+'.png')).exists() else 'Poster missing'}; {rel(config_file)}",
            conclusion="Protocol-specific arm snapshot. S4 is an image/structure compromise; J2 improves pixel-perceptual metrics but no broad structure/style result is implied.",
            limitations="Copied result bundle lacks raw training configs, per-run completion markers, terminal checkpoints and hashes. This row indexes evaluation-backed historical evidence, not verified terminal training identity.")
        runs.append(run)
        links.append(source_link("matrix_raw_result",run_id,rel(result),1,run_id,"exact arm-specific result.json","high"))
        links.append(source_link("matrix_paired_samples",run_id,rel(batch),1,run_id,"arm result sibling CSV","high"))
        if (poster_root/(arm+'.png')).exists():links.append(source_link("matrix_poster",run_id,rel(poster_root/(arm+'.png')),1,run_id,"exact arm poster; visual support only","medium"))
        observations.append(dict(run_id=run_id,source_key=f"{arm}:endpoint",source_file=rel(result),source_row=1,protocol="Top10 val100 N=100" if s_arm else "heldout187 N=187",step="50000" if s_arm else "5000",n=metrics.get("n","UNKNOWN"),metrics_json=json.dumps(metrics,ensure_ascii=False,sort_keys=True),metric_source=rel(result)))


def add_historic_config_runs(runs, links):
    # Config-bearing run instances are training-run candidates only where a dated runtime log exists.
    config_paths=sorted(p for p in ROOT.rglob("resolved_config.json") if ".git" not in p.parts and "_upload" not in p.parts and "docs/method" not in p.as_posix())
    for cfg_path in config_paths:
        folder=cfg_path.parent
        date_match=__import__("re").search(r"20\d{6}-\d{6}", folder.as_posix())
        if not date_match: continue
        logs=[folder/name for name in ("log.txt","train.log","train.jsonl","training.log") if (folder/name).is_file()]
        if not logs: continue
        log=logs[0]
        text=log.read_text(encoding="utf-8",errors="replace")
        config=read_json(cfg_path)
        instance_path=folder.relative_to(ROOT).as_posix()
        run_id=f"instance:{instance_path}"
        if any(r["run_id"]==run_id for r in runs): continue
        stopped=bool(re.search(r"SIGTERM|KeyboardInterrupt|stopped=true|Stopped by",text,re.I))
        errors=bool(re.search(r"Traceback|RuntimeError|Error during training loop|Exception",text,re.I))
        nums=__import__("re").findall(r"(?:step=|step\s+)(\d+)",text,re.I)
        step=int(nums[-1]) if nums else "UNKNOWN: no step token in log"
        smoke=any(t in folder.name.lower() for t in ("probe","smoke","bench","preflight"))
        terminal_markers=list((folder/"checkpoints").glob("*.pt.done")) if (folder/"checkpoints").is_dir() else []
        has_eval=bool(list(folder.rglob("complete.json"))) or bool(list(folder.rglob("eval_auto_*.json")))
        status="SMOKE_PROFILE" if smoke else "FAILED" if errors else "ABORTED" if stopped else "PARTIAL"
        basis_suffix=""
        if status=="PARTIAL" and terminal_markers and has_eval:
            status="PARTIAL"
            basis_suffix="; checkpoint markers and evaluation artifacts exist, but no stop/completion marker establishes the actual terminal training horizon"
        evidence_files=[rel(cfg_path),rel(log)]
        completion=folder/"completion.json"
        marker_dir=folder/"checkpoints"
        sha_value="UNKNOWN"; checkpoint="UNKNOWN"
        if completion.is_file():
            done=read_json(completion);step=done["step"];sha_value=done.get("checkpoint_sha256","UNKNOWN");checkpoint=done.get("checkpoint","UNKNOWN");evidence_files.append(rel(completion))
            if done.get("stopped"):
                status="ABORTED"
            elif has_eval:
                status="COMPLETED"
                basis_suffix="; completion stopped=false and evaluation artifact exists in run folder"
            else:
                status="PARTIAL"
                basis_suffix="; training completion stopped=false, but no local run evaluation artifact was found"
        elif marker_dir.is_dir():
            markers=sorted(marker_dir.glob("*.pt.done"),key=lambda p:p.name)
            if markers and markers[-1].stat().st_size:
                marker=read_json(markers[-1]);sha_value=marker.get("sha256","UNKNOWN");checkpoint=str(markers[-1])[:-5]
                marker_step=marker.get("step", "")
                if marker_step not in ("", None): step=marker_step
        seed=config["global_seed"] if "global_seed" in config else config["seed"] if "seed" in config else "UNKNOWN"
        rows=load_csv(LEGACY)
        runtime_path=folder.relative_to(ROOT).as_posix()
        legacy_match=[x for x in rows if x["run_dir"].replace("/assets_results/","/")==runtime_path or x["cfg_path"].replace("/assets_results/","/")==cfg_path.relative_to(ROOT).as_posix()]
        alias_ids=";".join(x["run_id"] for x in legacy_match)
        if alias_ids:
            for source_id in alias_ids.split(";"):
                exact_alias=next((r for r in legacy_match if r["run_id"]==source_id),{})
                links.append(source_link("legacy_registration_runtime_join",source_id,rel(LEGACY),"run_id="+source_id,run_id,
                    "run_dir/config path exact after documented rescue normalization and same unique instance timestamp","high",
                    "Legacy source row and runtime candidate are linked; this is an evidence attachment, not an additional run identity."))
        runs.append(make_run(run_id,"legacy_runtime_candidate",config.get("experiment_name",folder.name),"runtime_directory_with_resolved_config_and_log",status,
            f"Status derived from {rel(log)}; final completion marker {'present' if completion.is_file() else 'absent'}{basis_suffix}.",
            date_actual=date_match.group(0)[:8],hardware="UNKNOWN: runtime log does not bind physical GPU identity",model=config.get("model") or config.get("architecture") or "UNKNOWN",
            parameters="UNKNOWN: no per-checkpoint parameter audit",parent_checkpoint=config.get("resume_full") or config.get("resume") or config.get("pretrained") or "UNKNOWN",
            parent_sha256="UNKNOWN: no initialized parent SHA binding",data_version=config.get("data_csv") or config.get("train_csv") or "UNKNOWN",vae_contract=config.get("vae_path") or config.get("vae") or "UNKNOWN",
            conditioning=json.dumps({k:v for k,v in config.items() if any(t in k for t in ("cond","glyph","skel","callig","writer","script","char"))},ensure_ascii=False,sort_keys=True),
            objective=config.get("diffusion_type") or config.get("objective") or "UNKNOWN",optimizer=config.get("optimizer","UNKNOWN"),
            learning_rate_and_schedule=f"lr={config.get('lr',config.get('learning_rate','UNKNOWN'))}; scheduler={config.get('lr_schedule','UNKNOWN')}; log tail {text[-450:]}",
            batch_global_micro=f"global={config.get('global_batch_size',config.get('batch','UNKNOWN'))}; micro={config.get('microbatch','UNKNOWN')}",
            precision=config.get("precision") or config.get("amp_dtype") or "UNKNOWN",ema=config.get("ema_decay") or "UNKNOWN",seed=seed,
            steps_planned=config.get("max_steps") or config.get("epochs") or "UNKNOWN",steps_requested=config.get("max_steps") or "UNKNOWN",steps_actual=step,stop_flag=stopped,
            evaluation_protocol=config.get("eval_protocol") or config.get("eval_csv") or "UNKNOWN: log or config does not identify a frozen eval contract",
            checkpoint=checkpoint,checkpoint_sha256=sha_value,evidence_grade="E1" if completion.is_file() else "E1 partial log/config",
            evidence_paths="; ".join(evidence_files)+(f"; legacy_registration_alias={alias_ids}" if alias_ids else ""),
            conclusion="Indexed as an original runtime-directory candidate, not merged solely by a model name.",
            limitations="Checkpoint terminal state, exact model/data SHA, and necessary evaluation status must be independently bound before marking completed."))
        links.append(source_link("runtime_config_log",run_id,rel(cfg_path),1,run_id,"resolved_config and dated run directory; exact log adjacent","high"))
        links.append(source_link("runtime_log",run_id,rel(log),1,run_id,"dated run directory adjacent to resolved config","high"))
