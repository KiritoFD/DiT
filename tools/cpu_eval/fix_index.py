"""Remove repeated NPZ member reads from dataset startup."""
from pathlib import Path

path = Path('/root/Workspace/DiT/src/utils/latent_dataset.py')
source = path.read_text()
old = '''                for j, iid in enumerate(d["img_ids"]):
                    names[int(iid)] = str(d["names"][j])'''
new = '''                shard_ids = d["img_ids"]
                shard_names = d["names"]
                names.update((int(iid), str(name)) for iid, name in zip(shard_ids, shard_names, strict=True))'''
if old not in source:
    raise ValueError('Expected source block missing')
path.write_text(source.replace(old, new, 1))
print('Patched', path)
