# -*- coding: utf-8 -*-
"""S4 -> new8 起点权重适配（条件层重映射，非 strict resume）。

规则（可复现、无静默猜测）：
  · writer embedding 旧 11 行(10 named + null) -> 新 9 行(8 named + null)
      新 0..7 = 随机初始化(与旧表无关)，新 null 行沿用旧 null 行。
      用户已确认「新词表从头定义 8 writer」，不继承旧 Top10 语义。
  · script embedding 旧 4 行(3 named + null) -> 新 5 行(4 named + null)
      楷0/行1/隶2 沿用旧同名行；草2 新行用旧 3 体均值初始化；新 null 沿用旧 null。
  · 其余权重逐键复制，形状不变；任何其它形状差异直接报错。
输出: assets/new8_20261115/s4_init_new8.pt (含 config + delta/ema)
"""
import argparse, copy, json, os, torch

p = argparse.ArgumentParser()
p.add_argument('--s4', default='assets/imported_4090/S4_0050000.pt')
p.add_argument('--out', default='assets/new8_20261115/s4_init_new8.pt')
a = p.parse_args()

ck = torch.load(a.s4, map_location='cpu', weights_only=False)
cfg = dict(ck['config'])
cfg['num_writers'] = 8
cfg['num_scripts'] = 4
cfg['data_csv'] = 'assets/new8_20261115/train.csv'
cfg['callig_remap_json'] = 'assets/new8_20261115/callig_remap.json'
cfg['char_remap_json'] = 'assets/new8_20261115/char_remap.json'
cfg['font_remap_json'] = 'assets/new8_20261115/font_remap.json'
cfg['condition_tables_root'] = 'assets/new8_20261115'
cfg['eval_csv'] = ''
cfg['latent_shards_dir'] = 'assets/new8_20261115/latents'
cfg['std_soft_root'] = 'assets/new8_20261115/std_bbox64'
cfg['freeze_writer_table'] = False     # 新词表必须训练

# 旧模型: writer (10+1,32), script (3+1,16)
OLD_W, NEW_W = 10, 8
OLD_S, NEW_S = 3, 4
W_KEYS = [k for k in ck['ema'] if k.endswith('writer.weight')]
S_KEYS = [k for k in ck['ema'] if k.endswith('script.weight')]
assert len(W_KEYS) == 1 and len(S_KEYS) == 1, (W_KEYS, S_KEYS)
wk, sk = W_KEYS[0], S_KEYS[0]

out = {'architecture': ck.get('architecture') or 'latent_cnn_unet_v1',
       'config': cfg, 'step': 0, 'args': ck.get('args')}
for state in ('ema', 'delta'):
    if state not in ck:
        continue
    sd = {k: v.clone() for k, v in ck[state].items()}
    old_w = sd.pop(wk)
    old_s = sd.pop(sk)
    assert old_w.shape == (OLD_W + 1, 32), old_w.shape
    assert old_s.shape == (OLD_S + 1, 16), old_s.shape
    torch.manual_seed(90)
    new_w = torch.randn(NEW_W + 1, 32) * old_w[:-1].std() * 0.5
    new_w[-1] = old_w[-1]                       # null row
    torch.manual_seed(91)
    new_s = torch.randn(NEW_S + 1, 16) * 0.02
    new_s[0] = old_s[0]                        # 楷
    new_s[1] = old_s[1]                        # 行（旧 font_remap 0/3/4 -> 0/1/2）
    new_s[3] = old_s[2]                        # 隶
    new_s[2] = old_s[:3].mean(0)               # 草 = 旧三体均值
    new_s[-1] = old_s[-1]                      # null row
    sd[wk] = new_w
    sd[sk] = new_s
    out[state] = sd

# optimizer/scaler/rng 不继承（换协议，重新起训）
os.makedirs(os.path.dirname(a.out), exist_ok=True)
torch.save(out, a.out)
print('wrote', a.out, os.path.getsize(a.out))
print('writer', wk, tuple(out['ema'][wk].shape), 'script', sk, tuple(out['ema'][sk].shape))
