"""Generate predictions and compute exact entity-string precision/recall/F1."""
import argparse,json,time,random
from collections import Counter
from pathlib import Path

import torch
from datasets import load_dataset
from peft import PeftModel
from transformers import AutoModelForCausalLM,AutoTokenizer

BASE="Qwen/Qwen2.5-0.5B-Instruct"
PROMPT='Extract Hindi named entities (PER, ORG, LOC). Return only JSON: {"entities":[{"text":"...","type":"PER"}]}. Sentence: '
TYPES=("PER","ORG","LOC")
def normalize(s): return " ".join(str(s).split())
def gold_entities(row):
    names={1:("B","PER"),2:("I","PER"),3:("B","ORG"),4:("I","ORG"),5:("B","LOC"),6:("I","LOC")}; out=[]; buf=[]; kind=None
    for word,tag in zip(row["tokens"],row["ner_tags"]):
        p,t=names.get(int(tag),("O",None))
        if p!="I" or t!=kind:
            if buf: out.append((normalize(" ".join(buf)),kind)); buf=[]
            kind=None
        if p in ("B","I"): kind=t; buf.append(word)
    if buf: out.append((normalize(" ".join(buf)),kind))
    return out
def extract_json(s):
    try: return json.loads(s)
    except Exception: return None
def score(golds,preds):
    counts={t:Counter() for t in TYPES}; counts["ALL"]=Counter()
    for gold,pred in zip(golds,preds):
        for t in (*TYPES,"ALL"):
            g=Counter((x,k) for x,k in gold if t=="ALL" or k==t); q=Counter((x,k) for x,k in pred if t=="ALL" or k==t)
            counts[t]["tp"]+=(g&q).total(); counts[t]["fp"]+=(q-g).total(); counts[t]["fn"]+=(g-q).total()
    result={}
    for t,c in counts.items():
        p=c['tp']/(c['tp']+c['fp']) if c['tp']+c['fp'] else 0; r=c['tp']/(c['tp']+c['fn']) if c['tp']+c['fn'] else 0
        result[t]={**c,"precision":p,"recall":r,"f1":2*p*r/(p+r) if p+r else 0}
    return result
def bootstrap_ci(golds,preds,iterations=1000,seed=42):
    rng=random.Random(seed); n=len(golds); vals={k:[] for k in (*TYPES,"ALL")}
    for _ in range(iterations):
        ids=[rng.randrange(n) for _ in range(n)]; s=score([golds[i] for i in ids],[preds[i] for i in ids])
        for k in vals: vals[k].append(s[k]["f1"])
    return {k:[sorted(v)[int(.025*iterations)],sorted(v)[int(.975*iterations)]] for k,v in vals.items()}
def main():
    ap=argparse.ArgumentParser();ap.add_argument("--adapter");ap.add_argument("--output",default="outputs/predictions.jsonl");ap.add_argument("--limit",type=int);a=ap.parse_args()
    if not torch.cuda.is_available():raise SystemExit("CUDA GPU not available")
    tok=AutoTokenizer.from_pretrained(BASE); model=AutoModelForCausalLM.from_pretrained(BASE,torch_dtype=torch.float16,low_cpu_mem_usage=True)
    if a.adapter:model=PeftModel.from_pretrained(model,a.adapter)
    model.to("cuda").eval();ds=load_dataset("ai4bharat/naamapadam","hi",split="test",trust_remote_code=True); ds=ds.select(range(min(len(ds),a.limit))) if a.limit else ds
    golds=[];preds=[];invalid=0;tok_counts=[];start=time.perf_counter(); out=Path(a.output);out.parent.mkdir(parents=True,exist_ok=True)
    with out.open("w",encoding="utf-8") as f:
        for row in ds:
            sentence=" ".join(row["tokens"]); prompt=PROMPT+sentence+"\nJSON:"
            inputs=tok(prompt,return_tensors="pt",truncation=True,max_length=512).to("cuda");tok_counts.append(len(inputs.input_ids[0]))
            with torch.inference_mode(): gen=model.generate(**inputs,max_new_tokens=128,do_sample=False,pad_token_id=tok.eos_token_id)
            raw=tok.decode(gen[0][inputs.input_ids.shape[1]:],skip_special_tokens=True).strip(); obj=extract_json(raw)
            entities=[]
            valid = isinstance(obj,dict) and set(obj)=={"entities"} and isinstance(obj.get("entities"),list)
            if valid:
                valid = all(isinstance(e,dict) and set(e)=={"text","type"} and isinstance(e.get("text"),str) and e.get("type") in TYPES for e in obj["entities"])
            if not valid: invalid+=1
            else:
                for e in obj["entities"]:
                    entities.append((normalize(e["text"]),e["type"]))
            gold=gold_entities(row); golds.append(gold);preds.append(entities)
            f.write(json.dumps({"entities":[{"text":x,"type":t} for x,t in entities]},ensure_ascii=False)+"\n")
    elapsed=time.perf_counter()-start
    scores=score(golds,preds)
    report={"scores":scores,"bootstrap_95pct_f1_ci":bootstrap_ci(golds,preds),"bootstrap_seed":42,"bootstrap_iterations":1000,"invalid_output_fraction":invalid/len(ds),"rows":len(ds),"avg_input_tokens":sum(tok_counts)/len(tok_counts),"gpu_inference_seconds":elapsed,"matching":"exact entity text after whitespace normalization; duplicates counted as multisets; invalid output predicts no entities"}
    (out.parent/"metrics.json").write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding="utf-8")
    print(json.dumps(report,indent=2))
if __name__=="__main__":main()
