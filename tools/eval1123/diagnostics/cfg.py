"""Writer-only CFG on a fixed, writer-balanced Top8 diagnostic panel."""
from argparse import ArgumentParser
from pathlib import Path
import json
import sys
import time

import numpy as np
import torch
from PIL import Image
from diffusers import AutoencoderKL

from tools.eval1123.run import BANK, ROOT, rows, write_csv, write_json
from tools.eval1123.v11 import OUT


@torch.inference_mode()
def main():
    p=ArgumentParser(description=__doc__)
    p.add_argument("--runtime",type=Path,required=True)
    p.add_argument("--checkpoint",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--per-writer",type=int,default=4)
    p.add_argument("--batch",type=int,default=4)
    a=p.parse_args()
    sys.path.insert(0,str(a.runtime.resolve()))
    from src.unet.io import diffusion,load

    torch.set_num_threads(3)
    torch.cuda.set_per_process_memory_fraction(.40)
    torch.backends.cudnn.benchmark=False
    model,cfg,checkpoint=load(a.checkpoint,"cuda",use_ema=True)
    step=int(checkpoint["train_steps"])
    del checkpoint
    assert (cfg.num_writers,cfg.num_scripts,cfg.style_matrix_repr,cfg.style_matrix_injection)==(8,3,2,1)
    sf,shift=cfg.vae_scaling_factor,cfg.vae_shift_factor
    assert (sf,shift)==(.17382337054525954,1.227033472576295)
    assert cfg.eval_steps == 50
    model.to(memory_format=torch.channels_last)
    vae=AutoencoderKL.from_pretrained(
        "assets/remote96_rescue_20261122/support/pretrained_models/sd-vae-ft-ema",
        torch_dtype=torch.float32,
    ).cuda().eval()
    process=diffusion(cfg,evaluation=True)
    panel=rows(ROOT/"eval/eval_test200.csv")
    rng=np.random.default_rng(1123)
    selected=set()
    for w in range(8):
        candidates=[r for r in panel if int(r["calligrapher_id"])==w]
        if a.per_writer>=len(candidates):
            chosen=candidates
        else:
            # Spread the tiny diagnostic across as many observed scripts as possible.
            chosen=[]
            for s in sorted({r["script_id"] for r in candidates}):
                subset=[r for r in candidates if r["script_id"]==s]
                chosen.append(subset[rng.integers(len(subset))])
            pool=[r for r in candidates if r not in chosen]
            if len(chosen)>a.per_writer:
                chosen=[chosen[i] for i in rng.choice(len(chosen),a.per_writer,replace=False)]
            else:
                chosen.extend(pool[i] for i in rng.choice(len(pool),a.per_writer-len(chosen),replace=False))
        selected.update(r["img_id"] for r in chosen)
    panel=[r for r in panel if r["img_id"] in selected]
    keys={tuple(k):i for i,k in enumerate(json.loads((BANK/"glyph_keys.json").read_text(encoding="utf-8")))}
    masks=np.load(BANK/"eval_glyph.npy",mmap_mode="r")
    a.output.mkdir(parents=True,exist_ok=True)
    write_csv(a.output/"panel.csv",panel)
    settings=[1.,1.5,2.,3.]
    write_json(a.output/"protocol.json",dict(checkpoint=str(a.checkpoint),step=step,n=len(panel),batch=a.batch,
               guidance=settings,method="Writer-only CFG, script and STD retained",heun_steps=50,seed="90+img_id"))
    start=time.monotonic()
    for guidance in settings:
        folder=a.output/f"cfg_{guidance:g}"
        folder.mkdir(exist_ok=True)
        for k in range(0,len(panel),a.batch):
            rs=panel[k:k+a.batch]
            if all((folder/f'{r["img_id"]}.png').is_file() for r in rs):
                continue
            g=torch.from_numpy(np.stack([masks[keys[int(r["script_id"]),r["character"]]] for r in rs])).cuda().float()/255
            w=torch.tensor([int(r["calligrapher_id"]) for r in rs],device="cuda")
            s=torch.tensor([{0:0,3:1,8:2}[int(r["script_id"])] for r in rs],device="cuda")
            noise=torch.cat([torch.randn((1,4,32,32),device="cuda",
                generator=torch.Generator(device="cuda").manual_seed(90+int(r["img_id"]))) for r in rs])
            with torch.autocast("cuda",dtype=torch.bfloat16):
                z=process.ddim_sample_loop(model.forward_with_cfg,noise.shape,x_T=noise,
                    model_kwargs=dict(y_callig=w,y_script=s,g=g,cfg_scale=guidance),device="cuda")
            with torch.autocast("cuda",dtype=torch.float16):
                y=vae.decode(z.float()/sf+shift).sample.float()
            px=((y.clamp(-1,1)+1)*127.5).byte().cpu().permute(0,2,3,1).numpy()
            for r,im in zip(rs,px):
                path=folder/f'{r["img_id"]}.png'
                tmp=path.with_suffix(".tmp.png")
                Image.fromarray(im).save(tmp)
                tmp.replace(path)
            print(f"CFG {guidance:g}: {k+len(rs)}/{len(panel)} in {time.monotonic()-start:.1f}s total",flush=True)
    write_json(a.output/"status.json",dict(state="generated",images=len(panel)*len(settings),
               seconds=time.monotonic()-start))


if __name__=="__main__":
    main()

