# -*- coding: utf-8 -*-
"""Generate new8 S4-architecture SCRATCH spec from the S4 baseline template."""
import json, hashlib, copy
from pathlib import Path

tpl = json.load(open('S4_spec.json', encoding='utf-8'))
c = copy.deepcopy(tpl['config'])

# ---- scratch, no source ----
spec = dict(arm='new8_S4_scratch', machine='96', kind='plain',
            initialization='scratch', source='',
            config=c, milestones=[], identity={}, continues_identity=None)
spec['config'].pop('schedule_restart', None)

# ---- new data contract ----
c['num_writers'] = 8
c['num_scripts'] = 4
c['data_csv'] = 'assets/new8_20261115/train.csv'
c['latent_shards_dir'] = 'assets/new8_20261115/latents'
c['std_soft_root'] = 'assets/new8_20261115/std_bbox64'
c['char_remap_json'] = 'assets/new8_20261115/char_remap.json'
c['callig_remap_json'] = 'assets/new8_20261115/callig_remap.json'
c['font_remap_json'] = 'assets/new8_20261115/font_remap.json'
c['condition_tables_root'] = 'assets/new8_20261115'
c['eval_csv'] = ''                    # no heldout protocol yet; disable in-mem eval
c['eval_before_training'] = False
c['vae_path'] = 'pretrained_models/sd-vae-ft-ema'
c['vae_scaling_factor'] = 0.18215
c['vae_shift_factor'] = 0.0

# ---- from scratch: no STD deformation bank (requires 2.8GB rebuild otherwise) ----
c['std_shape_aug'] = 'off'
c['std_shape_cache'] = ''
c['std_soft_sigma_min'] = 0.65
c['std_soft_sigma_max'] = 0.65
c['std_soft_eval_sigma'] = 0.65
c['drop_path_max'] = 0.0

# ---- 2x4090 48G: global batch 512 fits; keep microbatch 256 for headroom ----
c['batch'] = 512
c['microbatch'] = 256
c['max_steps'] = 50000
c['lr_decay_steps'] = 50000
c['stop_at_step'] = 0
c['checkpoint_steps'] = []
c['ckpt_every'] = 2500
c['eval_every'] = 2500
c['log_every'] = 25
c['warmup'] = 1000
c['lr'] = 6e-5
c['seed'] = 90
c['output'] = 'assets/new8_20261115/runs/S4_scratch'
c['img_root'] = ''
c['workers'] = 8
c['compile'] = False                  # torch 2.13/cu132: avoid compile surprises on first run
c['null_writer_rows'] = False
c['pair_fraction'] = 0.3
c['writer_cond_lr'] = 5e-5
c['freeze_writer_table'] = False

# identity is the config + data hash, no parent/restart
h = hashlib.sha256(Path('new8_train_sha.txt').read_bytes()).hexdigest() if Path('new8_train_sha.txt').exists() else 'c5438c36f3cdbce641d4fd85e67b20b74ac597807777ab3e594bf66fad95a0eb'
spec['identity'] = dict(study='new8_S4_scratch', arm='new8_S4_scratch',
                        config=c, train_csv_sha256=h,
                        contract=dict(initialization='scratch', global_batch=512,
                                      seed=90, compile=False, steps=50000))
spec['milestones'] = [100, 500, 1000, 2500, 5000, 10000, 15000, 20000,
                      25000, 30000, 35000, 40000, 45000, 50000]

out = 'new8_S4_scratch.json'
json.dump(spec, open(out, 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
print(out)
print('keys', list(spec.keys()))
print('batch/micro', c['batch'], c['microbatch'], 'writers/scripts', c['num_writers'], c['num_scripts'])
