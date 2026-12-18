"""Audit Naamapadam Hindi split sizes, schemas, duplicates and exact cross-split overlap."""
import argparse, hashlib, json
from collections import Counter
from datasets import load_dataset

NAMES = {0: "O", 1: "B-PER", 2: "I-PER", 3: "B-ORG", 4: "I-ORG", 5: "B-LOC", 6: "I-LOC"}

def main():
    p=argparse.ArgumentParser(); p.add_argument("--output", default="outputs/data_audit.json"); p.add_argument("--sample-errors",type=int,default=30); a=p.parse_args()
    ds=load_dataset("ai4bharat/naamapadam","hi",trust_remote_code=True)
    keys={}; report={"observed_counts":{s:len(ds[s]) for s in ds},"schema":{},"within_split_duplicates":{},"cross_split_overlap":{},"tag_counts":{},"samples":{}}
    for split in ds:
        d=ds[split]; report["schema"][split]=d.features
        c=Counter(); seen=Counter(); samples=[]
        for row in d:
            toks=row.get("tokens",[]); tags=row.get("ner_tags",[])
            c.update(map(int,tags)); key=hashlib.sha256(" ".join(toks).encode("utf-8")).hexdigest(); seen[key]+=1
            if len(toks)!=len(tags) or any(int(t) not in NAMES for t in tags):
                if len(samples)<a.sample_errors: samples.append({"tokens":toks,"tags":tags,"issue":"token/tag length mismatch or unknown tag"})
        keys[split]=set(seen); report["within_split_duplicates"][split]=sum(n-1 for n in seen.values() if n>1)
        report["tag_counts"][split]={NAMES[k]:v for k,v in sorted(c.items())}; report["samples"][split]=samples
    splits=list(ds)
    for i,x in enumerate(splits):
        for y in splits[i+1:]: report["cross_split_overlap"][f"{x}:{y}"]=len(keys[x]&keys[y])
    from pathlib import Path
    out=Path(a.output); out.parent.mkdir(parents=True,exist_ok=True); out.write_text(json.dumps(report,ensure_ascii=False,indent=2,default=str),encoding="utf-8")
    print(json.dumps(report,ensure_ascii=False,indent=2,default=str))
if __name__=="__main__":main()
