from pathlib import Path
import base64,json,subprocess,time
files={'tools/style_matrix/runtime/train.py':'runs/c7_runtime.py','tools/style_matrix/velocity_pair.py':'tools/style_matrix/velocity_pair.py','tools/pred_bias/binary/train/train.py':'tools/pred_bias/binary/train/train.py'}
code="""from pathlib import Path
import base64,subprocess,os
d=Path('runs/clean7_pair')
print((d/'train.log').read_text().splitlines()[-2:])
assert not Path('/proc/3726289').exists()
assert (d/'S4/identity.json').read_text().find('early_dense_v1')>=0
assert int(subprocess.check_output(['nvidia-smi','--query-gpu=memory.free','--format=csv,noheader,nounits']).strip())>18000
assert subprocess.run(['tmux','has-session','-t','=clean7_pair']).returncode!=0
assert (d/'S4/checkpoints/0000100.pt.done').exists()
assert not (d/'interval_probe').exists()
"""
for dest,local in files.items():
 code+=f"Path('{dest}').write_bytes(base64.b64decode('{base64.b64encode(Path(local).read_bytes()).decode()}'))\n"
code+="""
(d/'interval_probe').mkdir()
for f in ['train.log','S4','spec.json']:
 (d/f).rename(d/'interval_probe'/f)
subprocess.run(['tmux','new-session','-d','-s','clean7_pair','bash runs/clean7_pair/start.sh >runs/clean7_pair/train.log 2>&1'],check=True)
print('started')
"""
for attempt in range(90):
 print(time.ctime(),attempt,flush=True)
 r=subprocess.run(['ssh','-o','BatchMode=yes','-o','ConnectTimeout=10','4090','cd /root/Workspace/DiT && /opt/conda/envs/cu121/bin/python -'],input=code.encode())
 if r.returncode!=255:
  raise SystemExit(r.returncode)
 time.sleep(10)
