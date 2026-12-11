# 历史 eval 图归档（从 4090 拉回，2026-11-01）

**来源**：4090 `/root/Workspace/xy/DiT`，只读抓取，未修改远端任何文件。
**规则**（`scratch/_stage_eval_imgs.sh`）：169,789 张历史 eval PNG 全量是 GB 级，不适合入库，
因此按「信息密度」而不是「数量」取：

1. **海报 / 网格 / 汇总图**：全部拉回（`poster*` `*summary*` `*grid*` `*panel*` 以及 `assets/posters/`）。
2. **小型评测元数据树**：`eval_hwd_20261029`、`full_eval_raw`、`eval_strata` 整树。
3. **面板样本**：每个 `eval_samples_ctrl/<step>/<set>/` 取前 6 张生成图 `g{i}.png` + 前 6 张真迹 `gt{i}.png`（确定性排序，可复现）。
4. **墨迹评测**：`assets/ink_eval/<子目录>/` 各取前 6 张。

抓取脚本若再执行，应先比对相对原仓库路径文件SHA，跳过已有原件副本。当前目录保留唯一抽样和无本机原件的证据图。

原归档有2,854个文件、132,053,932 bytes，其中2,767张PNG、116,229,035 bytes。本次逐SHA复核后删除47份精确副本（44 PNG共43,317,900 bytes、3 CSV共17,816 bytes，合计43,335,716 bytes）；规范仓库路径原件全部保留。剩余2,807个文件，其中2,723张PNG共72,911,135 bytes，以及唯一元数据和脚本。逐项duplicate→canonical path、bytes、SHA见[删除清单](../audits/eval_imgs_exact_duplicates_deleted.csv)。以上删除量是本地逻辑文件长度，不是远端磁盘实测回收量；抓取脚本本轮未修改，重建时应先比较相对源路径原件SHA，避免重新复制。

## 分布

| 区域 | 原始抽取文件数（已删除44个精确重复） | 历史抽取量/大小 |
|---|---|---|
| `docs/archive`（历史报告海报） | 36 | 30.3 MB |
| `assets/posters` | 10 | 17.0 MB |
| `assets/audits`（cohort/extreme 矩阵） | 936 | 15.0 MB |
| `assets/eval_hwd_20261029`（heldout 面板） | 62 | 12.3 MB |
| `assets/u100_control48_20261024` | 300 | 10.2 MB |
| `assets/generic48_kxl_top10_20261022` | 210 | 7.7 MB |
| `docs/experiments` | 2 | 5.5 MB |
| `assets/ink_eval` | 96 | 4.7 MB |
| `assets/p125_20261030`（P125 六段） | 216 | 4.1 MB |
| `assets/abc_20261031`（A/B/C 链） | 144 | 2.4 MB |
| 其余（style_matrix、style_focus、u100_pretrain、reference_top10、f_20261101 等） | — | 剩余 |

## 命名约定（便于对照）

- `eval_samples_ctrl/step{step:07d}/{eval200fix|seen|strict}/g{i}.png` — 生成样本，`i` 与面板 CSV 行序一致。
- 同目录 `gt{i}.png` — 对应真迹。
- `assets/p125_20261030/.../posters/` — 每次 in-queue 评测生成的拼图。

## 入库说明（重要）

仓库 `.gitignore:75` 有一条 `eval_samples*/` 规则，用来忽略训练/评测的**临时**面板输出。
本目录是**有意的历史归档**，因此用 `git add -f` 显式覆盖该规则；提交为
`07df3f1`（海报/网格/元数据）+ `19c836c`（面板样本）。后续如需追加同类归档，
同样需要 `git add -f`，并在提交信息里说明这是归档而非临时产物。

## 未拉回的部分（有意）

- 完整面板（每步 100–200 张）：体积是这里的两倍以上，且可用 `tools/p125/eval_cpu.py`
  在任何机器上按同一协议重算，重算比存图更可信。
- 权重（`.pt`）：不属于图像归档，见 [ckpts.md](../../../ckpts.md)。

## 复现抓取

```bash
# 远端暂存（不修改源目录）
scp scratch/_stage_eval_imgs.sh 4090:/tmp/ && ssh 4090 'bash /tmp/_stage_eval_imgs.sh'
ssh 4090 'cd /tmp && tar czf evalimgs.tar.gz evalimgs'
scp 4090:/tmp/evalimgs.tar.gz scratch/
tar xzf scratch/evalimgs.tar.gz -C docs/1031/eval_imgs --strip-components=1
```
