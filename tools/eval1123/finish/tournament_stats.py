"""Pair reversal, Bradley–Terry Elo, grouped bootstrap, rank audits."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
import json
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit
from scipy.stats import spearmanr

from tools.eval1123.geometry import _COMP_COLS
from tools.eval1123.run import OUT as V1, rows, write_csv, write_json
from tools.eval1123.v11 import OUT as V11, MIN_LINE
from .tournament import AXES, GROUPS, OUT

INDEX={k:i for i,k in enumerate(GROUPS)}
SLICES=(
    ("overall",lambda _:True),
    ("non_cursive",lambda r:int(r["script_id"])!=8),
    ("cursive",lambda r:int(r["script_id"])==8),
    ("ufsc",lambda r:r["split"]=="ufsc"),
)
AUTOMATIC=("border_line","speckle_cnt","micro_break","edge_band_distance",
           "geometry_w1_singleton","ocr_nll","patch_style_margin")


def canonical(value, reverse):
    if reverse and value in ("A","B"):
        return ("B" if value=="A" else "A")
    return value


def debias(records,journal):
    panels=[]
    for row in records:
        first,second=(journal.get((row["duel_id"],k)) for k in (0,1))
        answers=[q.get("answer") if q else None for q in (first,second)]
        if any(not a or set(a)!=set(AXES) for a in answers):
            continue
        a,b=answers
        r=dict(row)
        for axis in AXES:
            normalized=canonical(b[axis],True)
            r[axis+"_agreement"]=int(a[axis]==normalized)
            r[axis+"_hard_conflict"]=int({a[axis],normalized}=={"A","B"})
            r[axis]=a[axis] if r[axis+"_agreement"] else "Tie"
        panels.append(r)
    return panels


def fit(x,y,start=None):
    def objective(beta):
        scores=np.r_[beta,0.]
        margin=x@scores
        cost=(np.logaddexp(0,margin)-y*margin).sum()
        gradient=x.T@(expit(margin)-y)
        return cost,gradient[:-1]
    solution=minimize(objective,np.zeros(len(GROUPS)-1) if start is None else start,
                      method="L-BFGS-B",jac=True,bounds=[(-18,18)]*(len(GROUPS)-1))
    weights=np.r_[solution.x,0.]
    return 1500.+400./np.log(10.)*(weights-weights.mean()),solution.x


def ranking(records,resamples):
    rng=np.random.default_rng(1123)
    values=[]
    for label, predicate in SLICES:
        subset=[r for r in records if predicate(r)]
        glyphs=sorted({r["img_id"] for r in subset})
        if not glyphs:
            continue
        clusters=[np.array([i for i,r in enumerate(subset) if r["img_id"]==g]) for g in glyphs]
        x=np.zeros((len(subset),len(GROUPS)))
        for i,r in enumerate(subset):
            x[i,INDEX[r["first"]]]=1
            x[i,INDEX[r["second"]]]=-1
        boot=[np.concatenate([clusters[i] for i in rng.integers(len(clusters),size=len(clusters))])
              for _ in range(resamples)]
        for axis in AXES:
            y=np.array([{"A":1.,"B":0.,"Tie":.5}[r[axis]] for r in subset])
            elo,beta=fit(x,y)
            samples=np.array([fit(x[idx],y[idx],beta)[0] for idx in boot])
            baseline=INDEX["base20k"]
            for k,arm in enumerate(GROUPS):
                delta=samples[:,k]-samples[:,baseline]
                values.append(dict(slice=label,axis=axis,variant=arm,n_images=len(glyphs),n_duels=len(subset),
                                   elo=float(elo[k]),ci_lo=float(np.quantile(samples[:,k],.025)),
                                   ci_hi=float(np.quantile(samples[:,k],.975)),
                                   delta_base20k=float(elo[k]-elo[baseline]),
                                   delta_ci_lo=float(np.quantile(delta,.025)),
                                   delta_ci_hi=float(np.quantile(delta,.975))))
    return values


def metrics_for(ids):
    clean=rows(V11/"clean_reference.csv")
    admitted=OUT.parent/"probe/test200_predictions.csv"
    margins={(r["group"],r["img_id"]):float(r["margin"]) for r in rows(admitted)
             if r["margin"]} if admitted.exists() else {}
    groups=defaultdict(list)
    for r in clean:
        groups[int(r["writer_id"])].append([float(r[k]) for k in _COMP_COLS])
    groups={w:np.asarray(x) for w,x in groups.items()}
    stats={w:ref.std(0)+1e-6 for w,ref in groups.items()}
    frames=np.load(V11/"framing.npz")["values"]
    found={}
    for r,(edge,_) in zip(rows(V1/"per_image.csv"),frames,strict=True):
        v,g,w=r["group"],r["img_id"],int(r["writer_id"])
        if v not in GROUPS or g not in ids:
            continue
        one=np.array([float(r[k]) for k in _COMP_COLS])
        # For a single image W1(delta_x, ref) is the mean absolute difference.
        distance=(abs(groups[w]-one).mean(0)/stats[w]).mean()
        width=float(r["edge_blur"])
        found[v,g]=dict(border_line=int(edge>=MIN_LINE),speckle_cnt=float(r["speckle_cnt"]),
                        micro_break=float(r["micro_break"]),edge_band_distance=max(.5-width,width-1.5,0.),
                        geometry_w1_singleton=float(distance),ocr_nll=float(r["ocr_nll"]) if r["ocr_nll"] else None,
                        patch_style_margin=margins.get((v,g)))
    return found


def correlation(records):
    totals=defaultdict(list)
    for r in records:
        for axis in AXES:
            y={"A":1.,"B":0.,"Tie":.5}[r[axis]]
            totals[r["first"],r["img_id"],axis].append(y)
            totals[r["second"],r["img_id"],axis].append(1-y)
    ids={r["img_id"] for r in records}
    metrics=metrics_for(ids)
    first={r["img_id"]:r for r in records}
    data=[]
    for (v,g),r in metrics.items():
        if (v,g,"overall") not in totals:
            continue
        wins={k:float(np.mean(totals[v,g,k])) for k in AXES}
        data.append(dict(variant=v,img_id=g,script_id=first[g]["script_id"],split=first[g]["split"],
                         **r,**wins))
    result=[]
    for label,predicate in (*SLICES,("generated_only",lambda r:r["variant"]!="GT_raw")):
        for axis in AXES:
            for metric in AUTOMATIC:
                q=[r for r in data if predicate(r) and r[metric] is not None]
                x=[r[metric] for r in q]
                y=[r[axis] for r in q]
                rho=(float(spearmanr(x,y).statistic) if len(q)>=3 and len(set(x))>1 and len(set(y))>1 else None)
                result.append(dict(slice=label,axis=axis,metric=metric,n=len(q),n_images=len({r["img_id"] for r in q}),rho=rho))
    return result,data


def human_audit(directory,decisions):
    ballot=rows(directory/"human_ballot.csv")
    lookup={r["trial"]:r for r in rows(directory/"human_key.csv")}
    decisions={r["duel_id"]:r for r in decisions}
    result={}
    for axis in AXES:
        pairs=[]
        for r in ballot:
            h=r[axis].strip().capitalize()
            if h not in ("A","B","Tie"):
                continue
            key=lookup[r["trial"]]
            if key["duel_id"] in decisions:
                pairs.append((canonical(h,int(key["reverse"])),decisions[key["duel_id"]][axis]))
        result[axis]=dict(n=len(pairs),agreement=float(np.mean([a==b for a,b in pairs])) if pairs else None)
    return result


def main():
    p=ArgumentParser(description=__doc__)
    p.add_argument("--dir",type=Path,default=OUT)
    p.add_argument("--bootstrap",type=int,default=500)
    p.add_argument("--allow-partial",action="store_true")
    args=p.parse_args()
    out=args.dir
    records=rows(out/"duels.csv")
    expected={(row["duel_id"],reverse) for row in records for reverse in (0,1)}
    journal={}
    for line in (out/"judge.jsonl").read_text(encoding="utf-8").splitlines():
        item=json.loads(line)
        key=item["duel_id"],item["reverse"]
        if key not in expected or key in journal:
            raise ValueError(f"Unexpected or duplicate judgment: {key}")
        answer=item["answer"]
        if answer is not None and (set(answer)!=set(AXES) or not set(answer.values()) <= {"A","B","Tie"}):
            raise ValueError(f"Invalid judgment labels: {key}")
        journal[key]=item
    if not args.allow_partial and len(journal)!=len(expected):
        raise ValueError(f"Expected {len(expected)} calls, found {len(journal)}")
    decisions=debias(records,journal)
    assert decisions
    audit={"calls":len(journal),"malformed":sum(x["answer"] is None for x in journal.values()),
           "pairs_planned":len(records),"paired_valid":len(decisions),
           "by_axis":{axis:{"position_agreement":float(np.mean([r[axis+"_agreement"] for r in decisions])),
                            "hard_conflict":float(np.mean([r[axis+"_hard_conflict"] for r in decisions])),
                            "decisive":sum(r[axis]!="Tie" for r in decisions),
                            "raw_A":sum(x["answer"] is not None and x["answer"][axis]=="A" for x in journal.values()),
                            "raw_B":sum(x["answer"] is not None and x["answer"][axis]=="B" for x in journal.values())}
                      for axis in AXES}}
    audit["matches_overall"]={
        axis:dict(raw=sum(item["answer"] is not None and item["answer"][axis]==item["answer"]["overall"]
                          for item in journal.values()),
                  debiased=sum(row[axis]==row["overall"] for row in decisions))
        for axis in AXES if axis!="overall"
    }
    audit["human"]=human_audit(out,decisions)
    write_csv(out/"paired.csv",decisions)
    write_csv(out/"elo.csv",ranking(decisions,args.bootstrap))
    corr,data=correlation(decisions)
    write_csv(out/"per_image_winrate.csv",data)
    write_csv(out/"spearman.csv",corr)
    write_json(out/"judge_audit.json",audit)
    print(json.dumps(audit,ensure_ascii=False),flush=True)


if __name__=="__main__":
    main()
