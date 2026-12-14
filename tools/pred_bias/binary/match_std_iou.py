"""Match full training-set GT masks to labeled then nearby STD skeletons on CPU."""
import argparse
import csv
import json
import multiprocessing as mp
import time
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np
from skimage.morphology import skeletonize


WORKER_STD = 128
COARSE = 16


def skeleton_from_gray(gray, ink_is_bright):
    mask = gray >= 128 if ink_is_bright else gray < 128
    ys, xs = np.nonzero(mask)
    if len(xs) == 0:
        raise ValueError("Empty glyph mask")
    crop = mask[ys.min():ys.max() + 1, xs.min():xs.max() + 1].astype(np.float32)
    scale = WORKER_STD / max(crop.shape)
    size = (max(1, round(crop.shape[1] * scale)), max(1, round(crop.shape[0] * scale)))
    crop = cv2.resize(crop, size, interpolation=cv2.INTER_AREA) >= 0.5
    canvas = np.zeros((WORKER_STD, WORKER_STD), dtype=bool)
    y = (WORKER_STD - crop.shape[0]) // 2
    x = (WORKER_STD - crop.shape[1]) // 2
    canvas[y:y + crop.shape[0], x:x + crop.shape[1]] = crop
    return skeletonize(canvas)


def packed_and_coarse(skeleton):
    packed = np.packbits(skeleton.reshape(-1), bitorder="little")
    small = cv2.resize(skeleton.astype(np.uint8), (COARSE, COARSE), interpolation=cv2.INTER_AREA)
    feature = small.astype(np.float32).reshape(-1) / 255
    norm = np.linalg.norm(feature)
    feature /= max(norm, 1e-8)
    return packed, feature.astype(np.float16)


def image_job(job):
    row_id, image_path = job
    bgr = cv2.imread(image_path, cv2.IMREAD_UNCHANGED)
    if bgr.ndim == 3:
        gray = cv2.cvtColor(bgr[:, :, :3], cv2.COLOR_BGR2GRAY)
    else:
        gray = bgr
    gray = cv2.resize(gray, (WORKER_STD, WORKER_STD), interpolation=cv2.INTER_AREA)
    skel = skeleton_from_gray(gray, False)
    packed, coarse = packed_and_coarse(skel)
    return row_id, packed, coarse, int(skel.sum()), float(gray.mean())


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def std_bank(index_path, root):
    index = read_csv(index_path)
    paths = [(int(row["script_id"]), row["character"], root / row["path"], row["path"])
             for row in index]
    packed = np.empty((len(paths), WORKER_STD*WORKER_STD//8), np.uint8)
    coarse = np.empty((len(paths), COARSE*COARSE), np.float16)
    labels = []
    for i, (sid, char, path, rel) in enumerate(paths):
        gray = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
        gray = cv2.resize(gray, (WORKER_STD, WORKER_STD), interpolation=cv2.INTER_NEAREST)
        skeleton = skeleton_from_gray(gray, True)
        packed[i], coarse[i] = packed_and_coarse(skeleton)
        labels.append(dict(std_id=i, script_id=sid, character=char, path=rel))
    return labels, packed, coarse


def exact_iou(query_bits, target_bits):
    query = np.unpackbits(query_bits, bitorder="little")
    target = np.unpackbits(target_bits, bitorder="little")
    intersection = np.count_nonzero(query & target)
    union = np.count_nonzero(query | target)
    return intersection / union if union else 1.0


def baseline(args):
    start = time.monotonic()
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    root = args.images.resolve()
    rows = read_csv(root / "train_corrected.csv")
    master = read_csv(args.master.resolve())
    if len(rows) != len(master) or len(rows) != 124486:
        raise ValueError(f"Expected aligned 124486-row manifests, got {len(rows)} and {len(master)}")
    for i, (train, source) in enumerate(zip(rows, master, strict=True)):
        assert train["img_id"] == source["img_id"]
        assert Path(train["image_path"]).is_file()
    index_path = args.std_root.resolve() / "index.csv"
    stds, std_bits, std_features = std_bank(index_path, args.std_root.resolve())
    std_lookup = {(int(row["script_id"]), row["character"]): row["std_id"] for row in stds}
    gt_bits = np.lib.format.open_memmap(out / "gt_skeletons.npy", mode="w+", dtype=np.uint8,
                                        shape=(len(rows), WORKER_STD*WORKER_STD//8))
    gt_features = np.lib.format.open_memmap(out / "gt_coarse.npy", mode="w+", dtype=np.float16,
                                            shape=(len(rows), COARSE*COARSE))
    counts = Counter()
    baseline_rows = []
    jobs = ((i, row["image_path"]) for i, row in enumerate(rows))
    with mp.get_context("fork").Pool(args.workers) as pool:
        for done, result in enumerate(pool.imap_unordered(image_job, jobs, chunksize=args.chunksize), 1):
            row_id, bits, feature, skeleton_pixels, gray_mean = result
            gt_bits[row_id] = bits
            gt_features[row_id] = feature
            row, src = rows[row_id], master[row_id]
            sid, char = int(row["script_id"]), row["character"]
            std_id = std_lookup[(sid, char)]
            score = exact_iou(bits, std_bits[std_id])
            counts["rows"] += 1
            counts[f"slot:{row['slot_name']}"] += 1
            if score < .35: counts["iou_lt_035"] += 1
            if score < .45: counts["iou_lt_045"] += 1
            if score < .55: counts["iou_lt_055"] += 1
            if score < .65: counts["iou_lt_065"] += 1
            alias = json.loads(src["jdj_chars_json"]) if src["jdj_chars_json"] else []
            baseline_rows.append((row_id, std_id, score, skeleton_pixels, gray_mean,
                                  "|".join(alias), row["img_id"], char, row["script"], row["slot_name"]))
            if done % 5000 == 0:
                gt_bits.flush(); gt_features.flush()
                elapsed = time.monotonic()-start
                progress = dict(phase="baseline", done=done, total=len(rows),
                                rows_per_s=round(done/elapsed,1),
                                eta_s=round((len(rows)-done)/(done/elapsed)))
                print(json.dumps(progress), flush=True)
    gt_bits.flush(); gt_features.flush()
    with (out / "baseline_iou.csv").open("w", encoding="utf-8", newline="") as stream:
        writer=csv.writer(stream);writer.writerow(["row_id","std_id","skeleton_iou","gt_skeleton_pixels","gray_mean","source_aliases","img_id","character","script","slot_name"]);writer.writerows(baseline_rows)
    np.save(out/"std_skeletons.npy",std_bits);np.save(out/"std_coarse.npy",std_features)
    (out/"std_index.json").write_text(json.dumps(stds,ensure_ascii=False,indent=2),encoding="utf-8")
    stats = dict(counts=dict(counts), seconds=time.monotonic()-start, workers=args.workers,
                 image_shape=[WORKER_STD,WORKER_STD], std_count=len(stds), thresholds=[.35,.45,.55,.65],
                 std_root=str(args.std_root.resolve()), train_csv=str(root/"train_corrected.csv"))
    (out/"baseline_summary.json").write_text(json.dumps(stats,ensure_ascii=False,indent=2),encoding="utf-8")
    print(json.dumps(stats,ensure_ascii=False),flush=True)


def nearby(args):
    out=args.out.resolve();root=args.images.resolve()
    rows=read_csv(root/"train_corrected.csv")
    with open(out/"baseline_iou.csv",encoding="utf-8-sig",newline="") as stream:
        baseline=list(csv.DictReader(stream))
    stds=json.loads((out/"std_index.json").read_text(encoding="utf-8"))
    std_bits=np.load(out/"std_skeletons.npy",mmap_mode="r")
    std_features=np.load(out/"std_coarse.npy",mmap_mode="r").astype(np.float32)
    gt_bits=np.load(out/"gt_skeletons.npy",mmap_mode="r")
    gt_features=np.load(out/"gt_coarse.npy",mmap_mode="r")
    source=read_csv(args.master.resolve())
    by_script=defaultdict(list)
    lookup={}
    for item in stds:
        sid=int(item["script_id"]);by_script[sid].append(int(item["std_id"]))
        lookup[(sid,item["character"])]=int(item["std_id"])
    candidates=[r for r in baseline if float(r["skeleton_iou"]) < args.threshold]
    results=[]
    for batch_start in range(0,len(candidates),args.query_batch):
        batch=candidates[batch_start:batch_start+args.query_batch]
        groups=defaultdict(list)
        for row in batch:groups[int(rows[int(row["row_id"])]["script_id"])].append(row)
        for sid,qrows in groups.items():
            ids=np.asarray(by_script[sid],dtype=np.int64)
            matrix=gt_features[[int(r["row_id"]) for r in qrows]].astype(np.float32) @ std_features[ids].T
            top=np.argpartition(matrix,-args.coarse_topk,axis=1)[:,-args.coarse_topk:]
            for q_index,row in enumerate(qrows):
                row_id=int(row["row_id"]);src=source[row_id]
                proposed=set(int(ids[j]) for j in top[q_index])
                aliases=json.loads(src["jdj_chars_json"]) if src["jdj_chars_json"] else []
                for char in aliases:
                    candidate=lookup.get((sid,char))
                    if candidate is not None:proposed.add(candidate)
                current=int(row["std_id"]); gt=gt_bits[row_id]
                scored=[]
                for std_id in proposed:
                    score=exact_iou(gt,std_bits[std_id])
                    item=stds[std_id]
                    scored.append((score,std_id,item["character"],item["path"],
                                   item["character"] in aliases))
                scored.sort(reverse=True)
                best=scored[0]
                current_score=float(row["skeleton_iou"])
                record=dict(row_id=row_id,img_id=row["img_id"],script_id=sid,script=row["script"],
                    character=row["character"],slot_name=row["slot_name"],source_aliases=aliases,
                    current_iou=current_score,best_iou=best[0],best_character=best[2],
                    best_path=best[3],best_is_source_alias=best[4],gain=best[0]-current_score,
                    eligible_for_auto_review=(best[2]!=row["character"] and best[4] and best[0]>=args.min_best_iou and best[0]-current_score>=args.min_gain),
                    candidates=[dict(iou=s,character=c,path=p,source_alias=a) for s,_,c,p,a in scored[:args.save_topk]])
                results.append(record)
        print(json.dumps(dict(phase="nearby",done=min(batch_start+args.query_batch,len(candidates)),
            low_total=len(candidates),results=len(results)),ensure_ascii=False),flush=True)
    results.sort(key=lambda r:(r["eligible_for_auto_review"],r["gain"]),reverse=True)
    path=out/"nearby_candidates.jsonl"
    with path.open("w",encoding="utf-8") as stream:
        for row in results:stream.write(json.dumps(row,ensure_ascii=False)+"\n")
    summary=dict(low_iou_count=len(candidates),threshold=args.threshold,
        candidates=len(results),source_alias_gain_eligible=sum(r["eligible_for_auto_review"] for r in results),
        min_gain=args.min_gain,min_best_iou=args.min_best_iou,coarse_topk=args.coarse_topk,
        save_topk=args.save_topk)
    (out/"nearby_summary.json").write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding="utf-8")
    print(json.dumps(summary,ensure_ascii=False),flush=True)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--stage",choices=("baseline","nearby"),required=True)
    parser.add_argument("--master",type=Path,default=Path("data_audit/manifests/master.csv"))
    parser.add_argument("--images",type=Path,default=Path("runs/pred_bias_1212/raw_binary_v2"))
    parser.add_argument("--std-root",type=Path,default=Path("assets/top8_merged_v4_20261127/std_bbox64"))
    parser.add_argument("--out",type=Path,default=Path("runs/pred_bias_1212/std_iou_audit"))
    parser.add_argument("--workers",type=int,default=32)
    parser.add_argument("--chunksize",type=int,default=48)
    parser.add_argument("--threshold",type=float,default=.55)
    parser.add_argument("--coarse-topk",type=int,default=48)
    parser.add_argument("--save-topk",type=int,default=12)
    parser.add_argument("--query-batch",type=int,default=256)
    parser.add_argument("--min-gain",type=float,default=.12)
    parser.add_argument("--min-best-iou",type=float,default=.50)
    args=parser.parse_args()
    if args.stage=="baseline":baseline(args)
    else:nearby(args)


if __name__=="__main__":main()
