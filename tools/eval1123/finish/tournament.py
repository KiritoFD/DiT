"""Freeze a balanced 64-glyph six-arm tournament and blind calibration sheet."""
from argparse import ArgumentParser
from collections import Counter
import csv
from io import StringIO
import json
from pathlib import Path
import zipfile

import numpy as np
from PIL import Image, ImageDraw
from scipy.optimize import Bounds, LinearConstraint, milp

from tools.eval1123.run import BANK, ROOT, rows, write_csv, write_json
from tools.eval1123.v11 import OUT as V11
from .patch_data import DEST

OUT=DEST/"tournament"
GROUPS=("base20k","base30k","flux_w3_0750","flux_w6_1000","old_pt_B","GT_raw")
AXES=("structure","stroke_quality","aesthetics","style_match","overall")
SCRIPT_NAMES={"0":"楷书","3":"行书","8":"草书"}
BLIND_README="""# 40 对书法盲评

每张图上排左为 STD 标准字，右为同书家同书体的两张异字范字。下排左为 A，右为 B。评分表列出目标汉字和书体。按图号填写 A、B 或 Tie，证据不足时给 Tie。草书允许传统省写和连笔。

- structure 看字形、部件和草法。
- stroke_quality 看起收笔、转折、连接、断丝、残框和碎点。有意飞白可保留。
- aesthetics 看结体、重心、留白和笔势。
- style_match 看笔锋、肥瘦和提按是否接近范字。
- overall 给出综合选择。

候选来源已隐藏。请独立填完 `human_ballot.csv` 并交回该文件。
"""


def pick_panel(source, rng):
    writer=[np.array([int(r["writer_id"])==w for r in source],dtype=float) for w in range(8)]
    grass=np.array([int(r["script_id"])==8 for r in source],dtype=float)
    strata=["seen_all","cross_writer","ufsc","cross_script"]
    splits=[np.array([r["split"]==s for r in source],dtype=float) for s in strata]
    # Reserve meaningful coverage in all four panels. Remaining slots are seeded.
    result=milp(rng.random(len(source)),integrality=np.ones(len(source)),bounds=Bounds(0,1),
                constraints=LinearConstraint(np.stack(writer+[grass]+splits),
                [8]*8+[24,18,18,8,4],[8]*8+[24,64,64,64,64]),options={"time_limit":30})
    if result.x is None:
        raise ValueError(f"Panel optimization failed: {result.message}")
    selected=[r for r,v in zip(source,result.x) if v>.5]
    assert len(selected)==64 and sum(int(r["script_id"])==8 for r in selected)==24
    assert Counter(int(r["writer_id"]) for r in selected)=={w:8 for w in range(8)}
    return sorted(selected,key=lambda r:(int(r["writer_id"]),int(r["img_id"])))


def image(path):
    with Image.open(path) as x:
        return x.convert("RGB").resize((252,252),Image.Resampling.LANCZOS)


def join(std,anchors,a,b):
    canvas=Image.new("RGB",(504,560),"white")
    draw=ImageDraw.Draw(canvas)
    for index,(label,cell) in enumerate(zip(("STD","Style references","A","B"),(std,anchors,a,b))):
        left,top=252*(index%2),280*(index//2)
        canvas.paste(cell,(left,top+28))
        draw.rectangle((left,top,left+251,top+27),fill="#e5ecf1")
        draw.text((left+10,top+8),label,fill="#1d2b35")
    return canvas


def write_blind_bundle(directory):
    duels={row["duel_id"]:row for row in rows(directory/"duels.csv")}
    trials=rows(directory/"human_key.csv")
    blind_dir=directory/"blind_40"
    blind_dir.mkdir(exist_ok=True)
    ballots=[]
    for trial in trials:
        duel=duels[trial["duel_id"]]
        first,second=duel["first"],duel["second"]
        if int(trial["reverse"]):
            first,second=second,first
        cells=directory/"cells"/duel["img_id"]
        images=[]
        for name in ("std","anchors",first,second):
            with Image.open(cells/f"{name}.png") as cell:
                images.append(cell.convert("RGB"))
        filename=f'{trial["trial"]}.png'
        join(*images).save(blind_dir/filename)
        ballots.append(dict(trial=trial["trial"],file=f"blind_40/{filename}",
                            character=duel["character"],script=SCRIPT_NAMES[duel["script_id"]],
                            **dict.fromkeys(AXES,"")))
    if not (directory/"human_ballot.csv").exists():
        write_csv(directory/"human_ballot.csv",ballots)
    buffer=StringIO(newline="")
    writer=csv.DictWriter(buffer,fieldnames=list(ballots[0]))
    writer.writeheader()
    writer.writerows(ballots)
    output=directory/"human_blind_40.zip"
    pending=output.with_suffix(".zip.part")
    with zipfile.ZipFile(pending,"w",zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("README.md",BLIND_README)
        archive.writestr("human_ballot.csv",buffer.getvalue().encode("utf-8-sig"))
        for row in ballots:
            archive.write(directory/row["file"],row["file"])
    pending.replace(output)


def main():
    parser=ArgumentParser(description=__doc__)
    parser.add_argument("--blind-only",action="store_true")
    if parser.parse_args().blind_only:
        write_blind_bundle(OUT)
        return
    OUT.mkdir(parents=True,exist_ok=True)
    rng=np.random.default_rng(1123)
    v1=V11.with_name("five_dimension_eval_1123")
    test=[r for r in rows(v1/"per_image.csv") if r["group"]=="base20k"]
    panel=pick_panel(test,rng)
    pool=rows(V11/"clean_reference.csv")
    keys={tuple(x):i for i,x in enumerate(json.loads((BANK/"glyph_keys.json").read_text(encoding="utf-8")))}
    glyph=np.load(BANK/"eval_glyph.npy",mmap_mode="r")
    duel=[]
    panels=[]
    cells=OUT/"cells"
    cells.mkdir(exist_ok=True)
    for r in panel:
        id=r["img_id"]
        allowed=[x for x in pool if x["writer_id"]==r["writer_id"] and x["script_id"]==r["script_id"]]
        assert len({x["character"] for x in allowed})>=2,(id,r["script_id"],r["writer_id"])
        anchor1=allowed[rng.integers(len(allowed))]
        remainder=[x for x in allowed if x["character"]!=anchor1["character"]]
        anchor2=remainder[rng.integers(len(remainder))]
        panels.append({k:r[k] for k in ("img_id","character","writer_id","writer","script_id","split")} |
                      {"reference_id_1":anchor1["img_id"],"reference_id_2":anchor2["img_id"]})
        loc=cells/id
        loc.mkdir(exist_ok=True)
        idx=keys[int(r["script_id"]),r["character"]]
        std=Image.fromarray(255-glyph[idx,0]).convert("RGB").resize((252,252),Image.Resampling.BICUBIC)
        std.save(loc/"std.png")
        anchor=Image.new("RGB",(252,252),"white")
        for j,ref in enumerate((anchor1,anchor2)):
            anchor.paste(image(ref["path"]).resize((124,124),Image.Resampling.LANCZOS),(j*128,64))
        anchor.save(loc/"anchors.png")
        for arm in GROUPS:
            source=ROOT/"eval/gt_raw"/f"{id}.png" if arm=="GT_raw" else ROOT/"eval/samples"/arm/f"{id}.png"
            image(source).save(loc/(arm+".png"))
        cycle=list(rng.permutation(GROUPS))
        for j,first in enumerate(cycle):
            second=cycle[(j+1)%len(cycle)]
            duel.append(dict(duel_id=f"{id}_{j}",img_id=id,character=r["character"],writer_id=r["writer_id"],
                              script_id=r["script_id"],split=r["split"],first=first,second=second))
    write_csv(OUT/"panel.csv",panels)
    write_csv(OUT/"duels.csv",duel)
    assert len(duel)==384
    human=[]
    for writer in range(8):
        available=[r for r in panels if int(r["writer_id"])==writer]
        for pos in rng.choice(len(available),5,replace=False):
            glyph_id=available[pos]["img_id"]
            pairs=[r for r in duel if r["img_id"]==glyph_id]
            r=pairs[rng.integers(len(pairs))]
            reverse=int(rng.integers(2))
            label=f"{len(human)+1:02d}"
            human.append(dict(trial=label,duel_id=r["duel_id"],reverse=reverse,img_id=glyph_id))
    write_csv(OUT/"human_key.csv",human)
    write_blind_bundle(OUT)
    protocol=dict(n=len(panel),arms=list(GROUPS),pairs=len(duel),calls=2*len(duel),
        scripts=Counter(r["script_id"] for r in panels),splits=Counter(r["split"] for r in panels),
        seed=1123,schedule="randomized six-edge cycle per glyph, each arm degree two",
        anchor="two different characters from same writer/raw-script V1.1 clean pool",
        human_pairs=len(human))
    write_json(OUT/"protocol.json",protocol)
    with zipfile.ZipFile(OUT/"judge_inputs.zip","w",zipfile.ZIP_DEFLATED) as z:
        for f in (OUT/"panel.csv",OUT/"duels.csv",OUT/"protocol.json",*cells.rglob("*.png")):
            z.write(f,f.relative_to(OUT).as_posix())
    print(json.dumps(protocol,ensure_ascii=False),flush=True)


if __name__=="__main__":
    main()
