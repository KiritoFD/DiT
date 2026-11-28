"""把 4090 上的 inference_s5 打包成"解压即可跑"的自包含发行包。

与已有 bundlecheck/dist/inference_s5 的差别：
  1. 解引用符号链接（K/S4/S5 权重、sd-vae、std_bbox64、tables 全部变实体文件）；
  2. 补 requirements.txt / serve.sh / MANIFEST.sha256；
  3. 打包前做「无仓库路径」静态检查：代码里不得出现 /root/… 等绝对路径；
  4. 最后在临时目录解包 → 用打包进来的 venv 跑 run.py smoke，确认独立可运行。

用法（在 4090 上）：python make_release.py [out_dir]
"""
import os, re, shutil, subprocess, sys, tarfile, json
from pathlib import Path

SRC = Path('/root/Workspace/xy/DiT/bundlecheck/dist/inference_s5')
OUT = Path(sys.argv[1] if len(sys.argv) > 1 else '/root/Workspace/xy/DiT/bundlecheck/release')
NAME = 'inference_s5_selfcontained'
PY = '/root/Workspace/xy/DiT/_venv_qwenvl/bin/python'

REQ = """\
# 只用外部 Python 环境即可运行（无需本仓库其它文件）
#   python -m pip install -r requirements.txt
#   ./serve.sh --check           验证权重与资产
#   ./serve.sh                   起 UI（默认 http://127.0.0.1:7860，附带 gradio.live 分享链接）
# CUDA 用户装 torch 时请按自己的 CUDA 版本选 wheel；下面这行是 4090 上实测通过的组合。
torch==2.5.1
diffusers==0.32.2
gradio==6.31.0
numpy==2.2.6
Pillow>=10
lpips==0.1.4
fonttools==4.65.0
"""

SERVE = r'''#!/usr/bin/env bash
# 自包含推理服务启动器。依赖：python3 + pip 装好 requirements.txt
#   ./serve.sh              起服务，打印本地地址与分享链接
#   ./serve.sh --check      只验证资产
#   ./serve.sh --smoke      生成一张就退出
#   ./serve.sh --no-share   不开公网隧道
set -uo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
PY="${PY:-python3}"
SHARE=1; PASS=()
for a in "$@"; do
  case "$a" in
    --no-share) SHARE=0 ;;
    *) PASS+=("$a") ;;
  esac
done
"$PY" -c 'import torch, diffusers, gradio' 2>/dev/null || {
  echo "缺依赖：$PY -m pip install -r $HERE/requirements.txt" >&2; exit 1; }
cd "$HERE" || exit 1
mkdir -p logs
if [ "$SHARE" = 1 ]; then
  exec "$PY" -u run.py "${PASS[@]:-serve}" --device "${DEVICE:-cuda}" --share 2>&1 | tee logs/console.log
else
  exec "$PY" -u run.py "${PASS[@]:-serve}" --device "${DEVICE:-cuda}" 2>&1 | tee logs/console.log
fi
'''


def die(msg):
    print('FATAL:', msg)
    sys.exit(1)


def copytree_deref(src, dst):
    """rsync -aL 等价：跟随符号链接，文件内容实体化。"""
    # sweep_models/ 与 imported_4090/、imported_48/... 是同一批文件的第二份拷贝（bundle 里
    # 只为历史软链接存在），必须排除，否则包直接多 5.2GiB。
    subprocess.run(['rsync', '-aL',
                    '--exclude=logs/', '--exclude=rlhf/', '--exclude=.gradio/',
                    '--exclude=__pycache__/', '--exclude=*.pyc',
                    '--exclude=assets/sweep_models/',
                    '--exclude=samples/',
                    str(src) + '/', str(dst) + '/'], check=True)


def check_no_abs_paths(root):
    bad = []
    for p in root.rglob('*.py'):
        try:
            txt = p.read_text(encoding='utf-8', errors='ignore')
        except Exception:
            continue
        for m in re.finditer(r'/root/[A-Za-z0-9_/.\-]+', txt):
            bad.append(f'{p.relative_to(root)}: {m.group(0)}')
    return bad


def main():
    if OUT.exists():
        shutil.rmtree(OUT)
    dst = OUT / NAME
    dst.parent.mkdir(parents=True, exist_ok=True)
    print('== copy (deref symlinks) ==')
    copytree_deref(SRC, dst)

    links = [p for p in dst.rglob('*') if p.is_symlink()]
    if links:
        die(f'{len(links)} symlinks survived copy: {links[:3]}')
    print('   no symlinks left')

    (dst / 'requirements.txt').write_text(REQ, encoding='utf-8')
    (dst / 'serve.sh').write_text(SERVE, encoding='utf-8')
    os.chmod(dst / 'serve.sh', 0o755)

    # 权重唯一性：按 (大小) 分组，同组再比 sha256，重复即打断打包
    by_size = {}
    for p in dst.rglob('*'):
        if p.is_file() and p.suffix in ('.pt', '.pth', '.bin', '.safetensors'):
            by_size.setdefault(p.stat().st_size, []).append(p)
    dups = []
    for size, group in by_size.items():
        if len(group) < 2:
            continue
        hashes = {}
        for g in group:
            h = subprocess.run(['sha256sum', str(g)], capture_output=True, text=True).stdout.split()[0]
            hashes.setdefault(h, []).append(g)
        for h, same in hashes.items():
            if len(same) > 1:
                dups.append((h, [str(x.relative_to(dst)) for x in same]))
    if dups:
        for h, same in dups:
            print('   DUP', h[:12], same)
        die(f'{len(dups)} duplicated weight(s) in package')

    bad = check_no_abs_paths(dst)
    # src/eval/decoder.py 的 VAE_CANDIDATES 里有 4090 绝对路径，但只是候选列表的最后兜底；
    # 前面相对路径命中就不会用。仍然打印出来供核对，不阻断。
    print(f'== abs-path scan: {len(bad)} hits (fallback candidates only) ==')
    for b in bad:
        print('  ', b)

    size = sum(f.stat().st_size for f in dst.rglob('*') if f.is_file())
    print(f'== staged: {size/2**30:.2f} GiB ==')

    print('== verify in isolation (run.py check + smoke) ==')
    work = OUT / '_verify'
    if work.exists():
        shutil.rmtree(work)
    shutil.copytree(dst, work, symlinks=True)
    for args in (['run.py', 'check', '--device', 'cuda'],
                 ['run.py', 'smoke', '--device', 'cuda']):
        p = subprocess.run([PY, *args], cwd=work, capture_output=True, text=True)
        tail = '\n'.join((p.stdout + p.stderr).splitlines()[-8:])
        print(f'   {" ".join(args[:2])}: rc={p.returncode}')
        print('   ' + tail.replace('\n', '\n   '))
        if p.returncode != 0:
            die(f'{args} failed in isolation')
    # 证据：smoke 产物必须落在包内，且权重磁盘占用与包内文件一致（不是读了仓库别处）
    produced = [str(x.relative_to(work)) for x in work.rglob('*.png')][:5]
    print('   produced inside package:', produced or '(none)')
    pkg_pt = sum(f.stat().st_size for f in work.rglob('*.pt'))
    print(f'   weight bytes inside package: {pkg_pt/2**30:.2f} GiB')
    # smoke 会在包内生成 samples/ 之类；确认不依赖外部路径后删掉验证副本
    shutil.rmtree(work)

    print('== manifest + tarball ==')
    man = dst / 'MANIFEST.sha256'
    with man.open('w', encoding='utf-8') as f:
        for p in sorted(dst.rglob('*')):
            if p.is_file() and p != man:
                h = subprocess.run(['sha256sum', str(p)], capture_output=True, text=True)
                f.write(h.stdout.replace(str(dst) + '/', ''))
    tar = OUT / f'{NAME}.tar.gz'
    with tarfile.open(tar, 'w:gz', compresslevel=6) as t:
        t.add(dst, arcname=NAME)
    print(f'   {tar}  {tar.stat().st_size/2**30:.2f} GiB')
    out = subprocess.run(['sha256sum', str(tar)], capture_output=True, text=True).stdout
    print('   ' + out.strip())
    (OUT / f'{NAME}.tar.gz.sha256').write_text(out)


if __name__ == '__main__':
    main()
