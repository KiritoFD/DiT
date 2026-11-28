"""V1.1 calibration on cached test200, with no model training."""
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import argparse
import time

import cv2
import numpy as np
import torch

from .report import (
    PHYSICAL, OCR, SPLITS, buckets, group_rows, load_metrics, projected_w1,
    reference, sorted_query, writer_rows, write_rows, compute_comp_w1,
)
from .run import OUT as V1, write_json
from .vision import patch_projections

OUT = V1.with_name("five_dimension_eval_1123_v11")
BORDER_PIXELS = 3
MIN_LINE = 90  # >35% of 256
MAX_WIDTH = 6


def detect_frame(path):
    gray = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_GRAYSCALE)
    if gray.shape != (256, 256):
        gray = cv2.resize(gray, (256, 256), interpolation=cv2.INTER_AREA)
    inverse = 255-gray
    threshold, _ = cv2.threshold(inverse, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
    b = inverse >= np.clip(threshold, 64, 192)
    longest = 0
    for edge in (b, b[::-1], b.T, b.T[::-1]):
        for offset in range(BORDER_PIXELS):
            segment = edge[offset]
            # Require the run to be thin perpendicular to the edge; estimate
            # thickness at each column up to the first off pixel.
            forward = np.cumprod(edge[offset:offset+MAX_WIDTH+1], axis=0).sum(0)
            backward = np.cumprod(edge[offset::-1], axis=0).sum(0)
            narrow = segment & ((forward+backward-1) <= MAX_WIDTH)
            runs = np.flatnonzero(np.diff(np.r_[False, narrow, False]))
            if len(runs):
                longest = max(longest, int((runs[1::2]-runs[::2]).max()))
    ys, xs = np.nonzero(b)
    return longest, (int((xs.max()-xs.min()+1)*(ys.max()-ys.min()+1)) if len(xs) else 0)


def choose(data):
    eval_chars = {r["character"] for r in data if r["group"] == "base20k"}
    rng = np.random.default_rng(1123)
    chosen, audit, comparison = [], [], []
    for w, rs in sorted(writer_rows([r for r in data if r["group"] == "flux_ref"]).items()):
        eligible = [r for r in rs if r["character"] not in eval_chars and r["ink_ratio"] > 0]
        passed = [r for r in eligible if not r["border_line"]]
        sp = np.quantile([r["speckle_cnt"] for r in passed], .90, method="higher")
        covered = [r for r in passed if r["ocr_nll"] is not None and r["speckle_cnt"] <= sp]
        nll = np.quantile([r["ocr_nll"] for r in covered], .80)
        pool = sorted([r for r in covered if r["ocr_nll"] <= nll], key=lambda r:r["img_id"])
        picks = [pool[i] for i in sorted(rng.choice(len(pool), min(500,len(pool)),replace=False))]
        chosen.extend(picks)
        audit.append(dict(writer_id=w,writer=rs[0]["writer"],n_source=len(rs),eligible=len(eligible),
                          old_border_pass=sum(r["border_ink"]<=.005 for r in eligible),new_border_pass=len(passed),
                          new_border_reject=len(eligible)-len(passed),speckle_limit=float(sp),vocab_speckle_pass=len(covered),
                          nll_p80=float(nll),pool=len(pool),selected=len(picks),selected_top1=float(np.mean([r["ocr_top1"] for r in picks]))))
        for name, group in (("all_eligible",eligible),("old_border_pass",[r for r in eligible if r["border_ink"]<=.005]),
                            ("new_border_pass",passed),("rescued",[r for r in passed if r["border_ink"]>.005]),
                            ("selected",picks)):
            valid=[r for r in group if r["ocr_nll"] is not None]
            comparison.append(dict(writer_id=w,group=name,n=len(group),ocr_n=len(valid),
                              top1=float(np.mean([r["ocr_top1"] for r in valid])) if valid else None,
                              nll=float(np.mean([r["ocr_nll"] for r in valid])) if valid else None,
                              median_bbox=float(np.median([r["bbox_px"] for r in group])) if group else None))
    return chosen,audit,comparison


def morphology(data, clean):
    rows, geo = [], []
    groups=group_rows([r for r in data if r["group"] != "flux_ref"])
    groups["Clean_FLUX_v11"]=clean
    refs=writer_rows(clean)
    for name, records in groups.items():
        for label, rs in buckets(records).items():
            summary={}
            for metric in PHYSICAL + OCR + ("border_line","edge_low","edge_high","edge_band_distance"):
                values=[r[metric] for r in rs if r[metric] is not None]
                summary[metric]=float(np.mean(values)) if values else None
            rows.append(dict(variant=name,slice=label,n=len(rs),ocr_n=sum(r["ocr_nll"] is not None for r in rs),**summary))
            if name == "Clean_FLUX_v11":
                continue
            for w, subset in writer_rows(rs).items():
                score, metrics=compute_comp_w1(subset,refs[w])
                geo.append(dict(variant=name,slice=label,writer_id=w,n=len(subset),ref_n=len(refs[w]),d_geom=score,**metrics))
    write_rows(OUT/"morphology_ocr_by_slice.csv",rows)
    write_rows(OUT/"geometry_by_writer_slice.csv",geo)


def patches(data, clean):
    cases=[r for r in data if r["group"] != "flux_ref"] + clean
    p=OUT/"patch_projections.npz"
    if not p.exists():
        write_json(OUT/"status.json",dict(state="dino_patch",images=len(cases)))
        pts=list(patch_projections(cases,normalize=True))
        temp=p.with_suffix(".tmp.npz")
        np.savez(temp,offsets=np.r_[0,np.cumsum([len(x) for x in pts])],points=np.concatenate(pts))
        temp.replace(p)
    with np.load(p) as z:
        offsets,points=z["offsets"],z["points"]
    assert len(offsets) == len(cases)+1
    cases=[dict(r,i=i) for i,r in enumerate(cases)]
    buckets_ref=defaultdict(list)
    for r in cases:
        if r["group"] == "flux_ref":
            buckets_ref[r["script_id"],r["writer_id"]].append(r)

    def cloud(records):
        return np.concatenate([points[offsets[r["i"]]:offsets[r["i"]+1]] for r in records])

    refs={k:reference(cloud(rs)) for k,rs in buckets_ref.items()}
    by_script=defaultdict(list)
    for s,w in refs:
        by_script[s].append(w)
    support=[dict(script_id=s,writer_id=w,n=len(rs),wrong_candidates=len(by_script[s])-1)
             for (s,w),rs in sorted(buckets_ref.items())]
    write_rows(OUT/"patch_reference_support.csv",support)

    def score(name,label,s,w,rs,calibration=False):
        if (s,w) not in refs:
            return dict(variant=name,slice=label,script_id=s,writer_id=w,n=len(rs),ref_n=0,
                        tokens=0,swd=None,ssr=None,nearest_wrong_writer=None,nearest_wrong_swd=None,wrong_candidates=0)
        q=sorted_query(cloud(rs))
        own=buckets_ref[s,w]
        target=reference(cloud([r for i,r in enumerate(own) if i%5])) if calibration else refs[s,w]
        d=float(projected_w1(q,*target))
        alts={j:float(projected_w1(q,*refs[s,j])) for j in by_script[s] if j != w}
        k=min(alts,key=alts.get) if alts else None
        return dict(variant=name,slice=label,script_id=s,writer_id=w,n=len(rs),ref_n=len(own),
                    tokens=q.shape[1],swd=d,ssr=d/alts[k] if k is not None else None,
                    nearest_wrong_writer=k,nearest_wrong_swd=alts[k] if k is not None else None,wrong_candidates=len(alts))

    rows=[]
    gen=group_rows([r for r in cases if r["group"] != "flux_ref"])
    write_json(OUT/"status.json",dict(state="swd",images=len(cases),tokens=len(points)))
    for name,rs in gen.items():
        groups=defaultdict(list)
        for r in rs:
            key=(r["script_id"],r["writer_id"])
            groups["overall",*key].append(r)
            groups[r["split"],*key].append(r)
        rows.extend(score(name,label,s,w,items) for (label,s,w),items in sorted(groups.items()))
        print(f"V1.1 SWD {name}",flush=True)
    for (s,w),rs in sorted(buckets_ref.items()):
        if len(rs)>=5:
            rows.append(score("Clean_FLUX_selfsplit","overall",s,w,rs[::5],True))
    write_rows(OUT/"patch_swd_by_script_writer_slice.csv",rows)
    return len(cases),len(points)


def main():
    a=argparse.ArgumentParser()
    a.add_argument("--metrics-only",action="store_true")
    args=a.parse_args()
    OUT.mkdir(exist_ok=True)
    start=time.monotonic()
    write_json(OUT/"protocol.json",dict(
        source=str(V1/"per_image.csv"), frame=dict(outer_pixels=BORDER_PIXELS,min_run_px=MIN_LINE,max_width_px=MAX_WIDTH),
        edge_band=[.5,1.5], reference=dict(exclude_test_chars=True,per_writer=500,speckle_quantile=.90,target_nll_quantile=.80,seed=1123),
        dino=dict(normalization="ink-core P5 / distant-background P90, RGB 224",patch_ink_min=.15,projections=256,
                  compare="same raw script only",projection_seed=1123)))
    data=load_metrics(V1/"per_image.csv")
    cache=OUT/"framing.npz"
    if not cache.exists():
        cv2.setNumThreads(1)
        write_json(OUT/"status.json",dict(state="framing",images=len(data)))
        with ThreadPoolExecutor(8) as pool:
            values=np.array(list(pool.map(detect_frame,(r["path"] for r in data))))
        np.savez(cache,values=values)
    with np.load(cache) as z:
        values=z["values"]
    for r,(line,box) in zip(data,values,strict=True):
        width=r["edge_blur"]
        r.update(border_line=int(line>=MIN_LINE),longest_edge_line=int(line),bbox_px=int(box),
                 edge_low=int(width<.5),edge_high=int(width>1.5),edge_band_distance=max(.5-width,width-1.5,0.))
    clean,audit,compare=choose(data)
    write_rows(OUT/"clean_reference.csv",clean)
    write_rows(OUT/"clean_reference_audit.csv",audit)
    write_rows(OUT/"crop_ocr_audit.csv",compare)
    morphology(data,clean)
    if args.metrics_only:
        return
    torch.set_num_threads(3)
    torch.cuda.set_per_process_memory_fraction(.25)
    torch.backends.cudnn.allow_tf32=False
    torch.backends.cuda.matmul.allow_tf32=False
    count,tokens=patches(data,clean)
    write_json(OUT/"status.json",dict(state="complete",images=3000,gt=400,pool=16228,
          ref=len(clean),patch_images=count,tokens=tokens,seconds=time.monotonic()-start))


if __name__ == "__main__":
    main()
