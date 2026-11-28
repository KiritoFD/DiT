"""Pull the small, irreplaceable assets from 48 in ONE connection.

Why one connection: the 4090's sshd is documented to reject handshakes after ~20 rapid
connections (docs/108/02_sync_reconciliation.md §运维提示). That box is currently
unreachable, so 48 is the only lifeline to the data -- hammering it would lose the last
copy as well. Everything here is fetched with a single ssh call that tars on the far side
and streams back, rather than N scp invocations.

What is pulled and why it cannot be rebuilt:
  validation_val100.csv        the eval panel every metric in this session is computed on.
                               A rebuilt panel would not be the same samples, so every
                               number would stop being comparable.
  tables/font_remap.json       script id mapping; without it the script condition indexes
                               the wrong slots.
  tables/char_remap.json       character id mapping.
  matrix64/48/callig_remap.json  48's own writer remap.
  std_bbox64/ (15,001 files)   the STD soft-glyph cache the sampler conditions on. It IS
                               reproducible from the raster bank, but only on a machine
                               that still has the source rasters -- and that machine is
                               the one that just went away.
  p125_20261030/train100k_min.csv and swap_panel  writer-swap grid sources.

Deliberately NOT pulled here: std_shape_bank.pt (2.9 GB) and S5@85k (1.85 GB). Those are
GB-scale, and per AGENTS.md a transfer that large needs an explicit reason. They are
handled by pull_big.py with a size guard so the decision is visible rather than implicit.
"""
import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
HOST = '48'
REMOTE = '/home/ds/Workspace/DiT'

# (remote path relative to REMOTE, why)
ITEMS = [
    ('assets/u100_pretrain_20261024/validation_val100.csv',
     'eval panel -- all metrics depend on these exact samples'),
    ('assets/u100_pretrain_20261024/tables/font_remap.json',
     'script id mapping'),
    ('assets/u100_pretrain_20261024/tables/char_remap.json',
     'character id mapping'),
    ('assets/style_matrix_20261027/matrix64/48/callig_remap.json',
     "48's writer remap"),
    ('assets/generic48_kxl_top10_20261022/std_bbox64',
     'STD soft-glyph cache (15,001 files) -- sampler conditioning'),
    ('assets/p125_20261030/train100k_min.csv',
     'writer-swap grid source'),
    ('assets/p125_20261030/swap_panel',
     'writer-swap panel'),
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default=str(ROOT / 'assets/imported_48'))
    ap.add_argument('--dry-run', action='store_true')
    ap.add_argument('--include-bank', action='store_true',
                    help='also stream std_shape_bank.pt (2.9 GB)')
    a = ap.parse_args()

    dest = Path(a.out)
    dest.mkdir(parents=True, exist_ok=True)

    items = list(ITEMS)
    if a.include_bank:
        items.append(('assets/u100_pretrain_20261024/std_shape_bank.pt',
                      'STD shape bank (2.9 GB)'))

    paths = ' '.join(f"'{p}'" for p, _ in items)
    missing_check = ('for p in ' + ' '.join(f"'{p}'" for p, _ in items) + '; do '
                     '[ -e "$p" ] || echo "MISSING:$p"; done')
    print(f'source: {HOST}:{REMOTE}')
    print(f'dest  : {dest}')
    print(f'items : {len(items)}')
    for p, why in items:
        print(f'  {p}\n      ({why})')

    # One call verifies presence first: learning about a missing path after streaming 61 MB
    # would waste the connection budget this script exists to protect.
    print('\n--- presence check (single call) ---')
    r = subprocess.run(['ssh', '-o', 'ConnectTimeout=30', HOST,
                        f'cd {REMOTE} && {missing_check}'],
                       capture_output=True, text=True)
    missing = [ln.split('MISSING:', 1)[1].strip()
               for ln in r.stdout.splitlines() if ln.startswith('MISSING:')]
    if missing:
        print('MISSING on 48:')
        for m in missing:
            print(f'  {m}')
        if r.stderr.strip():
            print(r.stderr.strip()[:400])
        keep = [(p, w) for p, w in items if p not in missing]
        if not keep:
            print('\nnothing to transfer')
            return 1
        print(f'\ncontinuing with {len(keep)} of {len(items)} items')
        items = keep
        paths = ' '.join(f"'{p}'" for p, _ in items)
    else:
        print(f'all {len(items)} paths present')

    if a.dry_run:
        print('\ndry-run: would stream now')
        return 0

    # Single stream: tar on the far side, untar locally. One TCP session for everything,
    # and tar preserves the directory structure of std_bbox64 without 15k round trips.
    print('\n--- streaming (one connection) ---')
    remote_cmd = f'cd {REMOTE} && tar czf - {paths} 2>/dev/null'
    local_cmd = ['tar', 'xzf', '-', '-C', str(dest)]
    ssh = subprocess.Popen(['ssh', '-o', 'ConnectTimeout=30', HOST, remote_cmd],
                           stdout=subprocess.PIPE)
    untar = subprocess.Popen(local_cmd, stdin=ssh.stdout)
    ssh.stdout.close()
    untar.wait()
    ssh.wait()
    if ssh.returncode != 0 or untar.returncode != 0:
        print(f'transfer failed (ssh={ssh.returncode} tar={untar.returncode})')
        return 1

    print('\n--- landed ---')
    total = 0
    for p, _ in items:
        lp = dest / p
        if lp.is_dir():
            n = sum(1 for _ in lp.rglob('*'))
            sz = sum(f.stat().st_size for f in lp.rglob('*') if f.is_file())
            print(f'  OK  {p}  ({n} files, {sz / 2**20:.1f} MiB)')
            total += sz
        elif lp.is_file():
            sz = lp.stat().st_size
            print(f'  OK  {p}  ({sz / 1024:.1f} KiB)')
            total += sz
        else:
            print(f'  MISS {p}')
    print(f'\ntotal {total / 2**20:.1f} MiB -> {dest}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
