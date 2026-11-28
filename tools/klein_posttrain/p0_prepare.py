# -*- coding: utf-8 -*-
"""P0 编排器 — 数据映射、latent 重编/合成、对齐与 VAE 预检（队列阶段 P0）。

步骤:
  1. manifest: train.csv 每行配 Klein png，ink-IoU 筛选 -> manifest.csv/报告/预览板
  2. re-encode: tools/encode_aug_latents.py --scaling-factor 0.18215（复现训练坐标系）
  3. merge:    合成 latents_klein_a + 硬校验 + 解码 round-trip
  4. janitor:  基座 run 旧 ckpt 挪 /dev/shm（保留最近 2 个），根盘减压
  5. p0_report.json 汇总
幂等: 已有完整产物时各步跳过（报告存在且行数一致）。
"""
import argparse
import hashlib
import json
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(8 << 20), b''):
            h.update(block)
    return h.hexdigest()


def _encode_done(plan):
    """Klein latent 源的契约校验：优先已有 klein_latents_source，否则 latents_klein_v2。"""
    src = plan.get('klein_latents_source')
    prov_path = (Path(src) / 'PROVENANCE.json') if src else \
        (Path(plan['root']) / 'latents_klein_v2' / 'PROVENANCE.json')
    if not prov_path.exists():
        return None
    p = json.loads(prov_path.read_text(encoding='utf-8'))
    sf, shift = float(plan['vae_scaling_factor']), float(plan['vae_shift_factor'])
    if abs(float(p['scaling_factor']) - sf) > 1e-12 or abs(float(p['shift_factor']) - shift) > 1e-12:
        return None  # wrong contract -> (re-)encode
    return p


def _janitor(plan):
    """基座 run 只保留最近 2 个 ckpt，其余挪 /dev/shm（根盘紧张时才做）。"""
    import shutil
    free_gb = shutil.disk_usage(REPO).free / 2**30
    if free_gb > 60:
        print(f'[janitor] root disk {free_gb:.0f}G free, skip moving base checkpoints', flush=True)
        return []
    ck_dir = Path(plan['base']['run']) / 'checkpoints'
    keep = {c.name for c in sorted(ck_dir.glob('*.pt'))[-2:]}
    dst = Path('/dev/shm/DiT_96_ckpts') / plan['base']['run'].replace('/', '_')
    dst.mkdir(parents=True, exist_ok=True)
    moved = []
    for pt in sorted(ck_dir.glob('*.pt')):
        if pt.name in keep:
            continue
        done = Path(str(pt) + '.done')
        for src in (pt, done):
            if src.exists():
                (dst / src.name).unlink(missing_ok=True)
                shutil.move(str(src), str(dst / src.name))  # root overlay -> tmpfs
        moved.append(pt.name)
    if moved:
        print(f"[janitor] moved {len(moved)} base checkpoints -> {dst} "
              f"(kept on disk: {sorted(keep)})", flush=True)
    return moved


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--plan', required=True)
    a = ap.parse_args()
    plan = json.loads(Path(a.plan).read_text(encoding='utf-8'))
    root = Path(plan['root']); root.mkdir(parents=True, exist_ok=True)
    report = dict(started=time.strftime('%F %T'))

    # base checkpoint integrity first: everything forks from it
    base_ckpt = Path(plan['base']['ckpt'])
    done = json.loads(Path(str(base_ckpt) + '.done').read_text())
    if base_ckpt.stat().st_size != done['size'] or sha256(base_ckpt) != done['sha256']:
        raise ValueError('base checkpoint incomplete/corrupt: ' + str(base_ckpt))
    if done['step'] != plan['base']['step']:
        raise ValueError(f"base ckpt step {done['step']} != plan origin {plan['base']['step']}")
    report['base_ckpt_sha256'] = done['sha256']
    print(f"[p0] base checkpoint OK: {base_ckpt} @ step {done['step']}", flush=True)

    # 1. manifest
    from .build_klein_manifest import run as build_manifest
    if (root / 'manifest_report.json').exists():
        report['manifest'] = json.loads((root / 'manifest_report.json').read_text(encoding='utf-8'))
        print('[p0] manifest exists, skip', flush=True)
    else:
        report['manifest'] = build_manifest(plan, float(plan.get('threshold', 0.70)))

    # 2. Klein latents in the TRAINING coordinate system: reuse an existing source
    #    (klein_latents_source, e.g. the binary-contract encode) or re-encode.
    from .p0_encode import run_encode
    prov = _encode_done(plan)
    if prov is None:
        run_encode(plan)
        prov = _encode_done(plan)
        if prov is None:
            raise ValueError('Klein encode did not produce a valid PROVENANCE with the '
                             f"training contract (SF={plan['vae_scaling_factor']}, "
                             f"SHIFT={plan['vae_shift_factor']})")
    if prov['n_rows'] != report['manifest']['n']:
        raise ValueError(f"encoded rows {prov['n_rows']} != manifest rows {report['manifest']['n']}")
    src_label = plan.get('klein_latents_source') or str(Path(plan['root']) / 'latents_klein_v2')
    report['klein_latents'] = dict(source=src_label, n_rows=prov['n_rows'],
                                   n_shards=prov['n_shards'],
                                   scaling_factor=prov['scaling_factor'],
                                   shift_factor=prov['shift_factor'])
    print(f"[p0] klein latents OK: {src_label} {prov['n_rows']} rows "
          f"SF={prov['scaling_factor']}", flush=True)

    # 3. merge + validate
    print(f"[p0] importing merge module... {time.strftime('%T')}", flush=True)
    from .build_latents_klein_a import run as build_a
    print(f"[p0] merge module imported {time.strftime('%T')}", flush=True)
    marker = root / 'latents_klein_a' / 'PROVENANCE.json'
    if marker.exists():
        report['latents_klein_a'] = json.loads(marker.read_text(encoding='utf-8'))
        print('[p0] latents_klein_a exists, skip rebuild (delete it to force)', flush=True)
    else:
        report['latents_klein_a'] = build_a(plan)

    # 4. disk janitor on the base run
    report['janitor_moved'] = _janitor(plan)

    report['finished'] = time.strftime('%F %T')
    (root / 'p0_report.json').write_text(json.dumps(report, ensure_ascii=False, indent=2),
                                         encoding='utf-8')
    print('[p0] DONE ' + json.dumps({k: report[k] for k in
          ('manifest', 'latents_klein_a')}, ensure_ascii=False)[:400], flush=True)


if __name__ == '__main__':
    main()
