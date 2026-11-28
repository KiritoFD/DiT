"""Judge the frozen four-cell panel on a user-controlled CUDA host."""
import argparse
import base64
from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
from urllib.request import Request, urlopen
import csv
import json
from pathlib import Path
import re
import time

import torch
from PIL import Image, ImageDraw
from transformers import AutoProcessor, AutoModelForImageTextToText

AXES=("structure","stroke_quality","aesthetics","style_match","overall")
PROMPT="""你是中国书法视觉评审。四列从左到右是标准字、同书家同书体异字范字、候选 A、候选 B。只比较 A/B，不推测图片来源。标准字用于确认字和部件，草书允许传统省写连笔，不要求复制印刷字。参考范字用于观察笔法，不要求结体相同。判分标准：
structure：字与部件正确，草法合理，无缺画、误部件和畸形粘连。
stroke_quality：起收笔、转折和连接清楚自然，少断笔、残框和杂点；有意飞白不扣分。
aesthetics：重心、疏密、留白与笔势协调。
style_match：可见的起收笔、肥瘦与提按节奏接近范字。
overall：综合视觉质量。分不出高下或证据不足，给 Tie。先简短分别描述 A、B 各一个可见特点，例如笔画具体位置的清晰度、长边线、断笔或墨色，再对照判决。证据不足的分项给 Tie，不要因左右位置偏好作选择。最后输出合法 JSON，只含五个键 structure、stroke_quality、aesthetics、style_match、overall，各键的值只能是 A、B 或 Tie。"""


NUMERIC_PROMPT="""你在审核一组书法图。图中四列依次为 STD 标准字、两张同书家同书体异字范字、A、B。请分别对 A 与 B 评分，每项独立使用 0（明显不合格）到 4（优秀）的整数。空白或无有效字形结构分为 0，不把空白当作干净笔画。相同质量可以同分，不要求选胜者。草书允许省笔与连笔。structure 对应字形和草法，stroke_quality 对应笔画完整性、墨边、残框及杂点，aesthetics 对应结体、留白和笔势，style_match 对应范字的笔锋与提按，overall 为综合。
只返一个平面 JSON 对象，恰有十个整数键：A_structure、A_stroke_quality、A_aesthetics、A_style_match、A_overall、B_structure、B_stroke_quality、B_aesthetics、B_style_match、B_overall。不要使用嵌套对象。"""


def make_image(root,row,reverse,layout="row"):
    a,b=(row["second"],row["first"]) if reverse else (row["first"],row["second"])
    canvas=Image.new("RGB",(504,560) if layout=="grid" else (1008,280),"white")
    draw=ImageDraw.Draw(canvas)
    for j,(name,label) in enumerate(zip(("std","anchors",a,b),("STD","Style references","A","B"))):
        x,y=(252*(j%2),280*(j//2)) if layout=="grid" else (252*j,0)
        if name != "blank":
            with Image.open(root/"cells"/row["img_id"]/(name+".png")) as im:
                canvas.paste(im.convert("RGB"),(x,y+28))
        draw.rectangle((x,y,x+251,y+27),fill="#e5ecf1")
        draw.text((x+10,y+8),label,fill="#1d2b35")
    return canvas


def parse(text,mode):
    for snippet in re.findall(r"\{[^{}]+\}",text):
        try:
            obj=json.loads(snippet)
        except json.JSONDecodeError:
            continue
        if mode=="numeric":
            keys={f"{side}_{axis}" for side in ("A","B") for axis in AXES}
            if isinstance(obj,dict) and keys <= obj.keys() and all(type(obj[k]) is int and 0<=obj[k]<=4 for k in keys):
                return {k:("A" if obj["A_"+k]>obj["B_"+k] else "B" if obj["A_"+k]<obj["B_"+k] else "Tie")
                        for k in AXES}
        if mode=="direct" and isinstance(obj,dict) and all(str(obj.get(key)).lower() in ("a","b","tie") for key in AXES):
            return {key:str(obj[key]).capitalize() for key in AXES}
    return None


def server_call(endpoint, image, prompt, mode):
    buffer=BytesIO()
    image.save(buffer,format="PNG")
    url="data:image/png;base64,"+base64.b64encode(buffer.getvalue()).decode("ascii")
    if mode=="numeric":
        props={f"{side}_{axis}":{"type":"integer","minimum":0,"maximum":4} for side in ("A","B") for axis in AXES}
    else:
        props={axis:{"type":"string","enum":["A","B","Tie"]} for axis in AXES}
    if mode=="direct":
        props={"A_has_ink":{"type":"boolean"},"B_has_ink":{"type":"boolean"},**props}
        prompt += ("\n先看候选两格本身，在同一个 JSON 中记录 A_has_ink 和 B_has_ink。"
                   "只有白纸的候选记 false，仍有笔画记 true。若一格为空，结构与综合应判给非空的一格。"
                   "然后填写五项胜负，不输出额外文字。")
    payload={
        "model":"qwen38", "temperature":0, "max_tokens":180,
        "chat_template_kwargs":{"enable_thinking":False},
        "response_format":{"type":"json_schema","json_schema":{"name":"judgment","strict":True,
            "schema":{"type":"object","properties":props,"required":list(props),"additionalProperties":False}}},
        "messages":[{"role":"user","content":[{"type":"image_url","image_url":{"url":url}},
                                               {"type":"text","text":prompt}]}],
    }
    request=Request(endpoint.rstrip("/")+"/v1/chat/completions",data=json.dumps(payload).encode("utf-8"),
                    headers={"Content-Type":"application/json"})
    for attempt in range(3):
        try:
            with urlopen(request,timeout=180) as reply:
                response=json.load(reply)
            return response["choices"][0]["message"]["content"]
        except (OSError,ValueError,KeyError):
            if attempt==2:
                raise
            time.sleep(2+attempt)


@torch.inference_mode()
def main():
    p=argparse.ArgumentParser()
    p.add_argument("--inputs",type=Path,required=True)
    p.add_argument("--weights",type=Path)
    p.add_argument("--endpoint")
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--batch",type=int,default=6)
    p.add_argument("--limit",type=int)
    p.add_argument("--pilot",type=int)
    p.add_argument("--controls",action="store_true")
    p.add_argument("--mode",choices=("direct","numeric"),default="direct")
    p.add_argument("--layout",choices=("row","grid"),default="row")
    a=p.parse_args()
    if bool(a.weights)==bool(a.endpoint):
        p.error("specify exactly one of --weights and --endpoint")
    a.output.parent.mkdir(parents=True,exist_ok=True)
    with (a.inputs/"duels.csv").open(encoding="utf-8-sig",newline="") as f:
        duels=list(csv.DictReader(f))
    if a.pilot:
        duels=[duels[(i*len(duels))//a.pilot] for i in range(a.pilot)]
    if a.controls:
        selection=list({r["writer_id"]:r for r in duels}.values())[:4]
        for row in selection:
            id=row["img_id"]
            duels.append(dict(row,duel_id=f"control_blank_{id}",first="GT_raw",second="blank"))
            duels.append(dict(row,duel_id=f"control_same_{id}",first="GT_raw",second="GT_raw"))
    tasks=[(r,k) for r in duels for k in (0,1)]
    if a.limit:
        tasks=tasks[:a.limit]
    completed={}
    if a.output.exists():
        for line in a.output.read_text(encoding="utf-8").splitlines():
            q=json.loads(line)
            completed[q["duel_id"],q["reverse"]]=q
    todo=[(r,k) for r,k in tasks if (r["duel_id"],k) not in completed]
    if not a.endpoint:
        proc=AutoProcessor.from_pretrained(a.weights,local_files_only=True, min_pixels=1008*280,max_pixels=1008*280)
        proc.tokenizer.padding_side="left"
        torch.backends.cuda.matmul.allow_tf32=True
        dtype_kwargs={"torch_dtype":torch.float16} if "AWQ" in a.weights.name.upper() else {"dtype":torch.bfloat16}
        model=AutoModelForImageTextToText.from_pretrained(
            a.weights,local_files_only=True,device_map={"":"cuda"},attn_implementation="sdpa",**dtype_kwargs,
        ).eval()
    began=time.monotonic()
    print("judge_loaded",len(completed),len(todo),flush=True)
    with a.output.open("a",encoding="utf-8",buffering=1) as f:
        for k in range(0,len(todo),a.batch):
            batch=todo[k:k+a.batch]
            panels=[make_image(a.inputs,row,rev,a.layout) for row,rev in batch]
            texts=[]
            for row,_ in batch:
                script={"0":"楷书","3":"行书","8":"草书"}[row["script_id"]]
                prompt=f'待评汉字「{row["character"]}」，书体为{script}。\n'+(NUMERIC_PROMPT if a.mode=="numeric" else PROMPT)
                if a.layout=="grid":
                    prompt=prompt.replace("四列从左到右是标准字、同书家同书体异字范字、候选 A、候选 B。",
                                          "图片分两行，每行两格。上排左为标准字、右为同书家同书体异字范字。下排左为候选 A、右为候选 B。")
                    prompt=prompt.replace("图中四列依次为 STD 标准字、两张同书家同书体异字范字、A、B。",
                                          "上排两格为 STD 标准字、同书家同书体范字。下排左为 A，右为 B。")
                if a.endpoint:
                    texts.append(prompt)
                else:
                    msg=[{"role":"user","content":[{"type":"image"},{"type":"text","text":prompt}]}]
                    texts.append(proc.apply_chat_template(msg,tokenize=False,add_generation_prompt=True))
            if a.endpoint:
                with ThreadPoolExecutor(len(panels)) as pool:
                    answers=list(pool.map(lambda pair:server_call(a.endpoint,*pair,a.mode),zip(panels,texts)))
            else:
                t=proc(text=texts,images=panels,padding=True,return_tensors="pt").to("cuda")
                pred=model.generate(**t,do_sample=False,max_new_tokens=176,stop_strings=["}"],tokenizer=proc.tokenizer)
                answers=proc.batch_decode(pred[:,t.input_ids.shape[1]:],skip_special_tokens=True)
            for (row,rev),answer in zip(batch,answers,strict=True):
                rec=dict(duel_id=row["duel_id"],reverse=rev,answer=parse(answer,a.mode),raw=answer)
                f.write(json.dumps(rec,ensure_ascii=False)+"\n")
            if k%(a.batch*5)==0 or k+a.batch>=len(todo):
                print(f"judged {len(completed)+min(k+len(batch),len(todo))}/{len(tasks)} in {time.monotonic()-began:.1f}s",flush=True)


if __name__=="__main__":
    main()
