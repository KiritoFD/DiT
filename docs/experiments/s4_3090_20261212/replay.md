# S4 冻结权重复评记录，2026-12-12

[返回 3090 实验进展](../../../1212.md)

两次评测都在 RTX 3090 的 `/root/Workspace/DiT` 下完成。每段代码可单独通过 `OMP_NUM_THREADS=2 runs/kg_s4_agile/infra/venv/bin/python -Bu -` 的标准输入运行。只读本机已有权重、缓存和面板，无需访问服务。模型前向采用 CUDA BF16，评测批量 64，峰值模型进程张量分配约 1,169 MiB。性能数字不含其他进程。

## 同一批图，两种判决

按 `manifest.parquet` 中的书体和字符分组枚举全部异书家有序图对。C2 与 Wave2 复用同一批输入、书家映射和行序。旧同图分数由同次前向重建，与历史记录逐项核对到百分数小数点后两位。平分已计入分母，未计入胜数。

| 分支 | 同图胜数 / 46,444 | 跨图胜数 / 46,444 | 跨图平分 | 跨图楷书胜数 / 41,854 | 跨图行书胜数 / 4,590 |
|---|---:|---:|---:|---:|---:|
| G | 32,390 | 35,370 | 98 | 32,422 | 2,948 |
| T | 24,711 | 28,390 | 238 | 25,463 | 2,927 |
| B | 24,168 | 26,806 | 232 | 23,841 | 2,965 |
| M_img | 41,417 | 41,940 | 45 | 38,049 | 3,891 |
| M_T | 34,570 | 36,835 | 68 | 33,171 | 3,664 |
| M_full | 40,734 | 41,280 | 49 | 37,198 | 4,082 |

### 全几何相对图像的跨图变化

| 书体 | 书家对 | 有向判决 | 多判对次数 | 差值（百分点） |
|---|---|---:|---:|---:|
| 楷 | 颜真卿、王羲之 | 334 | −1 | −0.30 |
| 楷 | 颜真卿、欧阳询 | 764 | −2 | −0.26 |
| 楷 | 王羲之、欧阳询 | 40,756 | −848 | −2.08 |
| 行 | 王羲之、苏轼 | 526 | +21 | +3.99 |
| 行 | 王羲之、黄庭坚 | 1,978 | +87 | +4.40 |
| 行 | 王羲之、米芾 | 1,556 | +62 | +3.98 |
| 行 | 苏轼、黄庭坚 | 114 | +8 | +7.02 |
| 行 | 苏轼、米芾 | 78 | +8 | +10.26 |
| 行 | 黄庭坚、米芾 | 338 | +5 | +1.48 |

宋徽宗参与训练，但本次可配对的楷书验证行仅覆盖另外三位书家。下方代码使用过滤后的连续槽位，依次对应颜真卿、王羲之、欧阳询、宋徽宗、苏轼、黄庭坚、米芾。槽位 6 在这里代表米芾，原表的米芾 ID 是 7。来源编号取自几何 manifest，构建器重新编号，不能按编号直接连接原始 `rows.csv`。

逐一去掉每个来源组及其两端涉及的全部配对，总体差值范围为 −1.81 至 +4.15 个百分点。楷书涉及 7 个来源组，范围为 −2.08 至 +4.01，行书涉及 19 个来源组，范围为 +3.52 至 +4.67。两书体共享一个来源组。这些是敏感性范围，不能作为置信区间。

```python
from collections import defaultdict
from itertools import permutations
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import DataLoader
from tools.c2_critic.data import C2Dataset
from tools.c2_critic.model import C2Critic
from tools.single_trunk_critic.model import SingleTrunkCritic
from tools.single_trunk_critic.data import INPUT_CHANNELS
from tools.single_trunk_critic.train import model_input

root = Path("runs/kg_s4_agile")
meta = root / "cache/geometry_structure_v2/metadata.json"
train, val = (C2Dataset(meta, split) for split in ("train","val"))
C2Dataset.configure_trainable_slots(train,val)
assert (len(train),len(val)) == (113480,8564)
groups = defaultdict(list)
for i,r in enumerate(val.rows):
    groups[r["script_id"],r["character_id"]].append(i)
w,s,g = np.array([[r["c2_writer_slot"],r["script_id"],r["source_group_id"]] for r in val.rows]).T
a,b = np.array([(i,j) for rows in groups.values() for i,j in permutations(rows,2) if w[i]!=w[j]]).T
assert len(a)==46444 and np.all(s[a]==s[b])
glyph = np.array([r["character_id"] for r in val.rows])
print("groups, paired groups, rows, sources",len(groups),len(set(zip(s[a],glyph[a]))),len(set(a)),len(set(g[a])))
c2 = C2Critic(7,2)
models = {key:SingleTrunkCritic(7) for key in INPUT_CHANNELS}
for name,model in {"C2":c2,**models}.items():
    folder = root/"critic_structure_v2" if name=="C2" else root/"single_trunk"/name
    state = torch.load(folder/"best.pt",map_location="cpu",weights_only=False)
    model.load_state_dict(state["model"],strict=True)
    model.to("cuda",memory_format=torch.channels_last).eval().requires_grad_(False)
    print(name,state["step"])
scores = defaultdict(list)
with torch.inference_mode(), torch.autocast("cuda",dtype=torch.bfloat16):
    for batch in DataLoader(val,batch_size=64,num_workers=2,pin_memory=True):
        x,y,img = (batch[k].to("cuda",non_blocking=True,memory_format=torch.channels_last) for k in ("geom","std_geom","image"))
        out = c2(x,y,img)
        for k in ("G","T","B"):
            scores[k].append(out[k]["slot_logits"].float())
        for k,model in models.items():
            ch = INPUT_CHANNELS[k]
            scores[k].append(model(model_input(x[:,list(ch)],ch))["writer_logits"].float())
wins = {}
for k,v in scores.items():
    z = torch.cat(v).cpu().numpy()
    assert np.isfinite(z).all()
    same = z[a,w[a]] > z[a,w[b]]
    cross = z[a,w[a]] > z[b,w[a]]
    tie = z[a,w[a]] == z[b,w[a]]
    wins[k] = cross
    print(k,"same cross ties kai xing",int(same.sum()),int(cross.sum()),int(tie.sum()),
          *[int(cross[s[a]==t].sum()) for t in (0,3)])
for k in ("M_T","M_full"):
    diff = wins[k].astype(float)-wins["M_img"]
    loo = [diff[(g[a]!=t)&(g[b]!=t)].mean() for t in set(g[a])]
    print(k,"delta, leave-one-source-out range",diff.mean(),min(loo),max(loo))
    for t in (0,3):
        mask = s[a]==t
        print(t,"accuracy",*[wins[m][mask].mean() for m in ("M_img",k)])
        for keys in (glyph[a], 10*np.minimum(w[a],w[b])+np.maximum(w[a],w[b])):
            ids = sorted(set(keys[mask]))
            means = [diff[mask & (keys==j)].mean() for j in ids]
            print("groups, macro delta, wins",len(ids),np.mean(means),sum(x>0 for x in means))
            if len(ids)<10:
                print([(int(j),int((mask & (keys==j)).sum()),round(float(d),5)) for j,d in zip(ids,means)])
        subset = set(g[a][mask])
        print("sources",len(subset),"leave one out",np.round([diff[mask & (g[a]!=j) & (g[b]!=j)].mean() for j in sorted(subset)],5))
print("peak MiB",torch.cuda.max_memory_allocated()/2**20)
```

## Fsoft、WC 和 Field-FM

第一列灰度图重新提取参考骨架，第四列是已经量化到 8 位的预测值。阈值 96 为观察面板后追加的探索。WC 按旧缓存脚本的路径键逐一查当前清单，未读取图像内容。Field-FM 直接使用采样文件的浮点墨迹通道，显示面板经量化，墨率略有差异。

```python
from pathlib import Path
import csv, hashlib, json
import numpy as np
from PIL import Image
from scipy.ndimage import label
from tools.geometry_memmap.fields import build_fields
root = Path("runs/kg_s4_agile")
im = np.asarray(Image.open(root/"single_trunk/fsoft_pair110_probe/pair110_fsoft_4column.png")).reshape(12,128,512)
ref = np.stack([build_fields(x[:,:128].astype(np.float32)/255)[0][1] > 0.5 for x in im])
for threshold in (128,96):
    pred = im[:,:,384:] >= threshold
    tc,pc = [np.array([label(x,np.ones((3,3)))[1] for x in v]) for v in (ref,pred)]
    print(threshold,ref.sum(),pred.sum(),(ref&pred).sum(),tc.sum(),pc.sum(),(pc>tc).sum(),2*(ref&pred).sum()/(ref.sum()+pred.sum()))
wc = Path("../DiT-wc-20261211/assets/writer_supervision_top8")
files = set(p.name for p in (wc/"vae/train").glob("*.png"))
for name in ("train","val_source","test_source"):
    rows = list(csv.DictReader((wc/f"manifests/{name}.csv").open(encoding="utf-8-sig")))
    expected = {hashlib.sha256(r["image_path"].encode()).hexdigest()[:24]+".png" for r in rows}
    print(name,len(rows),len(expected),len(files),len(expected&files),len(expected-files))
folder = root/"field_fm_structure_v2/comparison/balanced"
rows = json.loads((folder/"F0_F1_pair110_manifest.json").read_text())["rows"]
ink = []
for row in rows:
    with np.load(folder/f"row_{row['row_id']}_fields.npz") as data:
        ink.append([(data["f0_I"] >= 0.5).mean(), (data["f1"][0] >= 0.5).mean()])
delta = np.diff(ink, axis=1)
print("ink",np.mean(ink,axis=0),delta.min(),delta.max(),delta.mean(),(delta>0).sum())
```
