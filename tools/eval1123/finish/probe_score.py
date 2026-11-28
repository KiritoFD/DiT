"""Apply an admitted writer probe to all original 15 evaluation panels."""
from argparse import ArgumentParser
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path

import cv2
import numpy as np
import torch

from tools.eval1123.run import OUT as V1,rows,write_csv,write_json
from .patch_data import OUT,crop
from .probe import ArcProbe,analyze,image_scores,save_metrics


def main():
    p=ArgumentParser()
    p.add_argument("probe_directory",type=Path)
    a=p.parse_args()
    card=json.loads((a.probe_directory/"best.json").read_text(encoding="utf-8"))
    if not card["admitted"] or card["accuracy"]<.75:
        raise ValueError("75% held-character raw admission gate not met")
    cv2.setNumThreads(1)
    torch.set_num_threads(4)
    torch.cuda.set_per_process_memory_fraction(.25)
    model=ArcProbe(pretrained=False).cuda().to(memory_format=torch.channels_last)
    model.load_state_dict(torch.load(a.probe_directory/"best.pt",map_location="cpu",weights_only=True),strict=True)
    masks=defaultdict(set)
    for r in rows(OUT/"panel.csv"):
        if r["split"]=="train":
            masks[int(r["script_id"])].add(int(r["writer_id"]))
    groups=defaultdict(list)
    for r in rows(V1/"per_image.csv"):
        if r["group"] not in ("GT_raw","GT_binary","flux_ref"):
            groups[r["group"]].append(r)
    result={}
    all_outputs=[]
    with ThreadPoolExecutor(8) as pool:
        for name,panel in groups.items():
            patches,counts=zip(*pool.map(crop,(r["path"] for r in panel)))
            chosen=np.flatnonzero(np.array(counts)>0)
            bank=np.stack(patches)[:,None]
            score=image_scores(model,bank,chosen,np.array(counts)[:,None],128)
            entries=analyze(score,[panel[i] for i in chosen],masks)
            result[name]=save_metrics(entries,a.probe_directory/(name+".csv")) | {"no_valid_patch":len(panel)-len(chosen)}
            all_outputs.extend(dict(group=name,**r) for r in entries)
    write_csv(OUT/"test200_predictions.csv",all_outputs)
    write_json(OUT/"test200_summary.json",result)


if __name__=="__main__":
    main()
