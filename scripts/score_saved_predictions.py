"""Score an already-generated predictions.jsonl against the official test labels (no model/GPU)."""
import argparse, json
from pathlib import Path
from datasets import load_dataset
from evaluate import bootstrap_ci, gold_entities, score

def main():
    p=argparse.ArgumentParser();p.add_argument("--predictions",required=True);p.add_argument("--output",required=True);a=p.parse_args()
    ds=load_dataset("ai4bharat/naamapadam","hi",split="test",trust_remote_code=True)
    lines=Path(a.predictions).read_text(encoding="utf-8").splitlines()
    if len(lines)!=len(ds): raise SystemExit(f"Prediction rows ({len(lines)}) != test rows ({len(ds)})")
    golds=[];preds=[];invalid=0
    for row,line in zip(ds,lines):
        try: obj=json.loads(line)
        except Exception: obj=None
        valid=isinstance(obj,dict) and set(obj)=={"entities"} and isinstance(obj.get("entities"),list)
        if valid: valid=all(isinstance(e,dict) and set(e)=={"text","type"} and isinstance(e.get("text"),str) and e.get("type") in ("PER","ORG","LOC") for e in obj["entities"])
        if not valid: invalid+=1; pred=[]
        else: pred=[(" ".join(e["text"].split()),e["type"]) for e in obj["entities"]]
        golds.append(gold_entities(row));preds.append(pred)
    report={"scores":score(golds,preds),"bootstrap_95pct_f1_ci":bootstrap_ci(golds,preds),"bootstrap_seed":42,"bootstrap_iterations":1000,"invalid_output_fraction":invalid/len(ds),"rows":len(ds),"matching":"exact entity text after whitespace normalization; duplicates counted as multisets; invalid output predicts no entities"}
    out=Path(a.output);out.parent.mkdir(parents=True,exist_ok=True);out.write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding="utf-8");print(json.dumps(report,ensure_ascii=False,indent=2))
if __name__=="__main__":main()
