# 数据与模型追加考古：本次补查原始证据

日期：2026-12-06。本页记录对原主题文档的追加核验、精确来源和未解决边界；只编辑方法文档及其旁置metadata记录，没有改训练代码、数据、模型权重、checkpoint或源结果。

## 数据源官方卡片

| 数据 | 官方来源读取 | 能确认 | 仍未知 |
|---|---|---|---|
| MCCD | [SCUT-DLVCLab/MCCD README](https://github.com/SCUT-DLVCLab/MCCD/blob/main/README.md) | 约33万隔离字图；10 scripts、15 dynasties、142 calligraphers；Baidu/OneDrive加密下载；须提交申请表及法律承诺，经审批取密码；标CC BY-NC-ND 4.0 / 非商业研究。 | 项目是否持有全量档案的申请批准、原始清单、分卷身份和可否向未来用户再分发没有本地回执佐证。 |
| HCSU | [官方HF卡片](https://huggingface.co/datasets/Tongji209/HCSU)及[数据许可范围](https://huggingface.co/datasets/Tongji209/HCSU/blob/main/DATA_LICENSE) | V1.0列39,307图：Wild 32,287、Bei 3,240、Tie 3,780；49书家、5种书体。V1.1更新7,020 Bei/Tie元数据。数据CC BY-NC 4.0，代码/文档Apache-2.0；Bei/Tie密码卡片可见，Wild分卷需邮件申请。 | 本项目选取版本、原始archive下载份数、逐图许可链未完整盘点；HF viewer 7.4k并非原始39,307统计。 |

数据文档已增加上述官方信息和许可边界。不得把官方license转写成项目私有复制/清洗/生成派生图被单独审批的结论。

## 冻结v2 clean manifest只读统计

3090 frozen path `/root/Workspace/DiT/data_audit/manifests_v2/clean.csv` 在本次仅作metadata stream读取。命令流程：从SSH stdin运行`/root/miniconda3/envs/flux_klein_clean/bin/python`脚本，先以1MiB block流算文件SHA，再以Python `csv.DictReader`流逐行累计训练列及来源字面、槽和格set/counter；没有输出CSV行、传输/保存CSV、运行remote audit pipeline或访问图片/GPU。

| 项 | 值 |
|---|---:|
| source bytes / SHA256 | 82,768,248 / `8846f56b4479310823584b8327bf3b9a813575f9cbc0923cdca4be67386f6231` |
| rows | 48,573 |
| training `character` unique | 2,563 |
| `character_literal` unique | 2,563 |
| Writer×Script slots / Writer×Script×training Character cells | 9 / 9,223 |
| singleton cells | 3,402 |

`g8_final_audit.json.characters=4067`源自124,486全量master，不是v2 clean distinct字数。捕获由[脚本](data_raw/clean_manifest_audit/stream_clean_manifest.py)、[实录stdout](data_raw/clean_manifest_audit/stream_clean_manifest.stdout.json)和[SHA绑定manifest](data_raw/clean_manifest_audit/capture_manifest.json)支持；本地无需复制82MB CSV。

## Top10 canonical / binary S4核数

仓库三种相邻“Top10/Top8数据”文档源并不等同：早期26,002 mid-clean `train.csv`；Top8 canonical Top10 P1/P2/S/J表23,485行（SHA前缀976b573d）；2026-11 raw binary S4 `train_binary.csv`独立16,228行。不是一个canonical表持续加行。

只读本地固定`assets/new8_20261115/train_binary.csv`：16,228行、3,866 Unicode `character`、15 slots、12,361精确cells、9,573 singleton cells；8位writer、脚本record集合{楷,行,草}、raw script id 0/3/8重映射为模型{0/1/2}。来源行统计为MCCD11,442、HCSU wild3,985、Bei447、Tie354，行计数与RAW选择/manifest摘要又有阶段差异，按文件hash而非总量混合。CSV SHA256 `669c22077b48f4aabc6e17cf4188ded6c274fb27fa472eef999d0daffddc81bd`。

`assets/new8_20261115/latents_binary/PROVENANCE.json`绑定4 shards、16,228 rows、编码mode，posterior.mode、SF/SHIFT与SD VAE仓库外路径、calibration n512。binary S4训练和评测观察已综合到[结果页](../research/results.md#2026-11-top8-binary-s4与flux后训练独立于full-clean)，实际checkpoint身份仍需单独绑定；该provenance本身不证明binary数据曾替代后续9槽full-clean。

## Binary test200支持度核数

按固定`train_binary.csv`逐行匹配历史test200，200字中181字在训练全局出现、19字全局未见；102项「书家×字」在训练中出现，其中86项精确「书家×书体×字」出现，16项只见同一书家另一书体；79项的字符只见于其他书家。训练与测试`img_id`交集为0。ID互斥不是作品来源隔离，三类支持不是互斥集合统计，报告overall OCR不能当作19个严格未见字的成绩。完整测试样本身份及test200像素材料见`assets/remote96_eval_20261121/README.md`和旁邻结果表；legacy报告不再承载这项研究结论。

## 编号/参数/实验矛盾追加核对

- `cold_start.py`与`matrix64.py`相同表示映射：S0 R0/I0，S1 R0/I1，S2 R0/I2，S3 R1/I2，S4 R2/I1，S5 R3/I1，S6 R0/I3，S7 R3/I3；schedule extension增加S8 R2/I3。老analysis plan/README和P125架构别名不总是同步，short name必须带code/spec rev。
- `docs/1031/SUMMARY_METRICS.md`显示S8 50k val100 `.6001/.3429/.2837/2.676`; S9 `.5981/.3454/.2767/2.381`，后者127.56M有独立Writer residual。均值不能跨187图S9数混用。
- Top10 S4配置记录总参数115,679,940；S/J S2-large文件114,011,012是backbone-only容量probe。不是同一口径的两个参数计数，S0/S1模块规模不可由S4总量代替。
- J0–J3第一代heldout187/5k结果：J0 `.6149/.3220/.3437/2.397`，J2 `.6198/.3150/.3447/2.236`，J3 `.6193/.3147/.3433/2.186` (SSIM/LPIPS-Alex/Ink-IoU/Frag)。配对bootstrap中J2−J0 SSIM +.0049[+.0039,+.0060]、LPIPS改善+.0069[+.0061,+.0079]，Writer/Skeleton不随像素改善同步。第二代G2J4–J7编号为显式内部号：共同Deep85 EMA分叉，各5k，J4–J6 U-Net image-gradient截断、J7回传；187 seed0指标高度接近，晋级pair为空；不要与早期J4–J7同名arm混同。
- 早期Calli物理VAE训练报告包含分项loss、观测与latent fit数，本篇vae.md已有追链。改名“更好VAE”不能替代从头重训同合同模型端比较。
- P0.5不是一个训练效果测试：150步预实验报告A/B worst20 Frag 2.611/2.275；random的A 1.567属于极性bug作废值。另一份后续ABC inversion以40字相对收敛重跑，A/B最终worst20 1.688/1.612、random20 1.199/1.344；数据及预算不同，不合并。vae.md明确写成两个事件。

## 读取范围

新增读取/核对：

- `assets/new8_20261115/summary.json`, `train_binary.csv`, `latents_binary/PROVENANCE.json`
- `assets/top8_merged_v4_20261127/PROVENANCE.json`, `assets/top8_merged_v4_20261127/s4_top8_merged.json`
- `assets/top8_clean_v5_train_20261128/spec.json`, `docs/1128/snapshot.json`
- `docs/1201/evidence.json`, `docs/1201/02_DATA_AND_PROTOCOL.md`旁系摘录、`Data.md`, `Disk.md`
- `docs/107/01_dataset_spec.md`, `docs/107/02_model_benchmarks.md`, `docs/107/03_evidence_grade_and_errata.md`
- `docs/TRAINING_RECIPES_S4_S5_K.md`, `docs/vae_latent_contract.md`, `docs/vae_training_recipe.md`, `tools/vae/DATA_PIPELINE.md`, `tools/vae/README.md`
- `assets/d_20261101/p1abc/abc.json`, `docs/1031/ABC_INVERSION.md`, `docs/1031/P05_TOPOLOGY_LOSS.md`, `assets/d_20261101/p05/p05.json`, `docs/1031/GAR_DECODER.md`
- `docs/1028/generation2.md`, `schedule64.md`, `later_stage.md`, `docs/1029/RESULTS_AND_PLAN_REVIEW.md`, `docs/1031/SUMMARY_METRICS.md`
- 官方MCCD/HCSU网页及HCSU license scope见[数据知识库](../data.md#来源许可与可获取性)；是网络页面证据，不代表仓库已下载上游包或获同一机构批准。
