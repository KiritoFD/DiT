"""Collect bounded, read-only evidence from the two existing SSH profiles."""
import json
import subprocess
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone, timedelta
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
DESTINATION = ROOT / 'docs/1128'
TRAIN_SCRIPT = r'''
import collections, csv, hashlib, json, subprocess, time
from pathlib import Path
import numpy as np
from PIL import Image
import torch
from src.unet.io import Config, build
root=Path('/root/Workspace/DiT')
phase=root/'assets/top8_clean_v5_train_20261128'
run=phase/'runs/S4_top8_clean_v5'
read=lambda path: json.loads(path.read_text()) if path.exists() else None
spec=read(phase/'spec.json')
model=build(Config(**spec['config']))
lines=[json.loads(line) for line in (run/'train.jsonl').read_text().splitlines() if line.strip()]
last=lines[-1]
rows=list(csv.DictReader((phase/'train.csv').open(encoding='utf-8-sig')))
allocation=read(phase/'allocation.json')
slots=[]
for slot in allocation['slots']:
 members=[row for row in rows if row['calligrapher']+'/'+row['script']==slot['slot']]
 groups=dict(collections.Counter(row['dataset_group'] for row in members))
 slots.append(dict(slot=slot['slot'],rows=len(members),characters=len({row['character'] for row in members}),
  groups=groups,target_fraction=slot['target_fraction'],eval_observations=slot['eval_observations'],
  expected_draws_per_image_20k={group:20000*512*slot['target_fraction']*fraction/groups[group]
   for group,fraction in slot['source_fraction'].items() if fraction and groups.get(group)}))
evaluations=[]
for label,folder in [('V4',root/'assets/top8_merged_v4_20261127/cpu_eval'),('V5',phase/'cpu_eval')]:
 for path in sorted(folder.glob('*/complete.json')):
  result=read(path)
  evaluations.append(dict(phase=label,step=int(path.parent.name),source=str(path),
    metrics=result['result']['eval200fix']))
base=root/'assets/top8_merged_v4_20261127/cpu_eval/0040672/eval_samples_ctrl/step0040672/eval200fix'
latest_complete=max(item['step'] for item in evaluations if item['phase']=='V5')
image_sets={'eval_gt':[base/f'gt{index}.png' for index in range(200)],
 'sampled_train_new':[Path(row['image_path']) for row in rows if row['dataset_group']=='new'][::1200][:96],
 'sampled_latest_generated':[phase/f'cpu_eval/{latest_complete:07d}/incremental/{index:04d}.png' for index in range(0,200,2)]}
pixels={}
for label,paths in image_sets.items():
 images=[np.asarray(Image.open(path).convert('L')) for path in paths]
 pixels[label]=dict(n=len(images),sizes=sorted({tuple(image.shape) for image in images}),
  non_endpoint_fraction_mean=float(np.mean([np.mean((image>0)&(image<255)) for image in images])),
  unique_gray_values_median=float(np.median([len(np.unique(image)) for image in images])))
markers=sorted((run/'checkpoints').glob('*.pt.done'))
marker=markers[-1]
checkpoint=marker.with_suffix('')
source_paths=['src/unet/model.py','src/unet/style/interface.py','src/unet/style/representations.py',
 'src/unet/style/injections.py','src/unet/style/diagnostics.py','tools/style_matrix/runtime/common.py',
 'tools/style_matrix/runtime/train.py','src/unet/io.py','tools/fid_compare/kid_check.py']
payload=dict(checked_unix=time.time(),run=str(run),latest=last,target_steps=60672,
 remaining_seconds=(60672-last['step'])/last['steps_per_s'],
 parameter_count=sum(parameter.numel() for parameter in model.parameters()),
 trainable_parameter_count=sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad),
 buffer_elements=sum(buffer.numel() for buffer in model.buffers()),
 checkpoint=dict(path=str(checkpoint),bytes=checkpoint.stat().st_size,marker=read(marker)),
 evaluation_status=read(phase/'cpu_eval/status.json'),completion=read(run/'completion.json'),
 process=subprocess.run(['bash','-c','pgrep -af "top8_clean_v5_trai[n]" || true'],
   capture_output=True,text=True).stdout.strip() or 'no matching process',
 gpu=subprocess.check_output(['nvidia-smi','--query-gpu=utilization.gpu,memory.used,memory.total','--format=csv,noheader'],text=True).strip(),
 dataset=dict(rows=len(rows),characters=len({row['character'] for row in rows}),
  groups=dict(collections.Counter(row['dataset_group'] for row in rows)),slots=slots),
 evaluations=evaluations,pixel_audit=pixels,
 diagnostics=dict(v4_40000=read(root/'assets/top8_merged_v4_20261127/runs/S4_top8_merged_v4/diagnostics/0040000.json'),
  v5_50672=read(run/'diagnostics/0050672.json')),
 source_sha256={path:hashlib.sha256((root/path).read_bytes()).hexdigest() for path in source_paths})
print(json.dumps(payload,ensure_ascii=False))
'''

CLEAN_SCRIPT = r'''
import json,subprocess,time
from pathlib import Path
root=Path('/root/Workspace/DiT_clean_v5_20261128')
read=lambda path: json.loads(path.read_text()) if path.exists() else None
print(json.dumps(dict(checked_unix=time.time(),root=str(root),
 status=read(root/'output/status.json'),done=read(root/'output/DONE.json'),
 config=read(root/'setup/performance/selected.json'),
 process=subprocess.run(['bash','-c','pgrep -af "worke[r].py" || true'],
   capture_output=True,text=True).stdout.strip() or 'no matching process',
 gpu=subprocess.check_output(['nvidia-smi','--query-gpu=utilization.gpu,memory.used,memory.total','--format=csv,noheader'],text=True).strip())))
'''


def remote(profile, interpreter, script):
    command = interpreter + ' -'
    if profile == '3090':
        command = ('cd /root/Workspace/DiT && OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 '
                   + command)
    result = subprocess.run(
        ['ssh', '-o', 'ConnectTimeout=15', profile, command],
        input=script, encoding='utf-8', capture_output=True, timeout=120)
    if result.returncode:
        raise RuntimeError(f'{profile}: {result.stderr.strip()}')
    return json.loads(result.stdout)


def main():
    DESTINATION.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(max_workers=2) as executor:
        training = executor.submit(remote, '3090',
            '/root/miniconda3/envs/flux_klein_clean/bin/python', TRAIN_SCRIPT)
        cleaning = executor.submit(remote, '4090',
            '/root/Workspace/DiT_clean_v5_20261128/venv/bin/python', CLEAN_SCRIPT)
        snapshot = dict(collected_at=datetime.now(timezone(timedelta(hours=8))).isoformat(),
                        training_3090=training.result(), cleaning_4090=cleaning.result())
    folder = ROOT / 'assets/fid_compare_v4_v5_20261128'
    snapshot['distribution_diagnostics'] = {
        name: json.loads((folder / name).read_text(encoding='utf-8-sig'))
        for name in ('protocol.json', 'results.json', 'kid_results.json', 'kid_stratified.json')}
    target = DESTINATION / 'snapshot.json'
    target.write_text(json.dumps(snapshot, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps(dict(path=str(target),collected_at=snapshot['collected_at'],
        training_step=snapshot['training_3090']['latest']['step'],
        cleaning_completed=snapshot['cleaning_4090']['status']['completed']),ensure_ascii=False))


if __name__ == '__main__':
    main()
