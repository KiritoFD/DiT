"""Resume S4 with compile and a larger execution microbatch."""
import json
from pathlib import Path
import subprocess

root = Path('/root/Workspace/DiT')
output = root / 'assets/top8_merged_20261127'
run = output / 'runs/S4_top8_merged'
spec = json.loads((output / 's4_top8_merged.json').read_text())
previous = json.loads((run / 'identity.json').read_text())
completion = json.loads((run / 'completion.json').read_text())
spec['config'].update(compile=True, microbatch=256)
spec['continues_identity'] = previous
spec['identity'] = dict(previous)
spec['identity']['config'] = spec['config']
spec['identity']['contract'] = dict(previous['contract'], compile=True)
path = output / 's4_top8_compiled.json'
path.write_text(json.dumps(spec, indent=2))
command = ['taskset', '-c', '10-19,30-39', '/root/miniconda3/envs/flux_klein_clean/bin/python', '-u',
           '-m', 'tools.style_matrix.runtime.train', '--spec', str(path), '--stop', '50000',
           '--resume', completion['checkpoint'], '--run', str(run)]
with (output / 'train_compiled.log').open('w') as handle:
    process = subprocess.Popen(command, cwd=root, stdout=handle, stderr=subprocess.STDOUT,
                               stdin=subprocess.DEVNULL, start_new_session=True)
print(json.dumps(dict(pid=process.pid, checkpoint=completion['checkpoint'], microbatch=256, compile=True)))
