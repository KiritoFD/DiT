"""Score completed CFG panel with the frozen V1.1 references."""
import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from tools.eval1123.geometry import eval_single_image
from tools.eval1123.report import reference, sorted_query, projected_w1, write_rows
from tools.eval1123.run import ASSETS, BANK, rows, write_json
from tools.eval1123.v11 import OUT, detect_frame, MIN_LINE
from tools.eval1123.vision import ocr, patch_projections


def aggregate(records, style):
    groups=defaultdict(list)
    for r in records:
        for key in ("overall",f'writer_{r["writer_id"]}',r["split"],
                    "actual_cursive" if r["script_id"]==8 else "actual_non_cursive"):
            groups[r["cfg"],key].append(r)
    results=[]
    for (cfg,key),rs in groups.items():
        summary=dict(cfg=cfg,slice=key,n=len(rs),ocr_n=sum(r["ocr_nll"] is not None for r in rs))
        for k in ("ocr_top1","ocr_top5","ocr_nll","std_feat_cos","bg_fog","speckle_cnt","micro_break","border_line","edge_band_distance"):
            values=[r[k] for r in rs if r[k] is not None]
            summary[k]=float(np.mean(values)) if values else None
        cells=[r for r in style if r["cfg"]==cfg and (key=="overall" or key==f'writer_{r["writer_id"]}')]
        for k in ("swd","ssr"):
            values=[(r[k],r["n"]) for r in cells if r[k] is not None]
            summary[k]=float(np.average([x for x,_ in values],weights=[n for _,n in values])) if values else None
        results.append(summary)
    return results


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory",type=Path)
    a=parser.parse_args()
    d=a.directory
    torch.set_num_threads(3)
    torch.cuda.set_per_process_memory_fraction(.25)
    torch.backends.cudnn.allow_tf32=False
    torch.backends.cuda.matmul.allow_tf32=False
    panel=rows(d/"panel.csv")
    lookup={int(r["img_id"]):r["split"] for r in rows(OUT.parent/"five_dimension_eval_1123/per_image.csv") if r["group"]=="base20k"}
    records=[]
    for cfg in (1.,1.5,2.,3.):
        for r in panel:
            p=d/f"cfg_{cfg:g}"/f'{r["img_id"]}.png'
            data=eval_single_image(p)
            data["border_line"]=int(detect_frame(p)[0]>=MIN_LINE)
            width=data["edge_blur"]
            data["edge_band_distance"]=max(.5-width,width-1.5,0.)
            records.append(dict(group=f"cfg_{cfg:g}",cfg=cfg,img_id=int(r["img_id"]),writer_id=int(r["calligrapher_id"]),
                                script_id=int(r["script_id"]),character=r["character"],split=lookup[int(r["img_id"])],
                                path=str(p),**data))
    for r,value in zip(records,ocr(records,ASSETS,BANK),strict=True):
        r.update(value)
    generated=list(patch_projections(records,normalize=True))
    ref_rows=rows(OUT/"clean_reference.csv")
    with np.load(OUT/"patch_projections.npz") as cache:
        offsets,raw=cache["offsets"],cache["points"]
    assert len(offsets)==1+3400+len(ref_rows)
    ref_groups=defaultdict(list)
    for i,r in enumerate(ref_rows,3400):
        ref_groups[int(r["script_id"]),int(r["writer_id"])].append(raw[offsets[i]:offsets[i+1]])
    refs={k:reference(np.concatenate(v)) for k,v in ref_groups.items()}
    del raw,ref_groups
    groups=defaultdict(list)
    for r,points in zip(records,generated,strict=True):
        groups[r["cfg"],r["script_id"],r["writer_id"]].append(points)
    style=[]
    for (cfg,s,w),parts in sorted(groups.items()):
        q=sorted_query(np.concatenate(parts))
        own=refs.get((s,w))
        alts={j:float(projected_w1(q,*x)) for (script,j),x in refs.items() if script==s and j!=w and q.shape[1]}
        worst=min(alts,key=alts.get) if alts else None
        swd=float(projected_w1(q,*own)) if own is not None and q.shape[1] else None
        style.append(dict(cfg=cfg,script_id=s,writer_id=w,n=len(parts),swd=swd,
                          ssr=swd/alts[worst] if swd is not None and worst is not None else None,
                          nearest_wrong_writer=worst,wrong_candidates=len(alts)))
    write_rows(d/"per_image.csv",records)
    write_rows(d/"style_by_writer_script.csv",style)
    write_rows(d/"summary.csv",aggregate(records,style))
    write_json(d/"scoring_status.json",dict(state="complete",images=len(records)))


if __name__=="__main__":
    main()
