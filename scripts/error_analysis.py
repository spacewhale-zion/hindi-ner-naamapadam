"""Create a review queue of test mistakes from predictions.jsonl."""
import argparse,json
from pathlib import Path
from prepare_data import row_to_entities
from datasets import load_dataset

def main():
    p=argparse.ArgumentParser();p.add_argument("--predictions",default="outputs/predictions.jsonl");p.add_argument("--output",default="outputs/error_review.jsonl");a=p.parse_args()
    ds=load_dataset("ai4bharat/naamapadam","hi",split="test",trust_remote_code=True)
    preds=[json.loads(x) for x in Path(a.predictions).open(encoding="utf-8")]
    if len(preds)!=len(ds): raise SystemExit(f"Prediction rows ({len(preds)}) != test rows ({len(ds)}); use predictions in original test order.")
    out=Path(a.output);out.parent.mkdir(parents=True,exist_ok=True); n=0
    with out.open("w",encoding="utf-8") as f:
        for i,(row,pred) in enumerate(zip(ds,preds)):
            gold=row_to_entities(row); gp={(e["text"],e["type"]) for e in gold}; pp={(e["text"],e["type"]) for e in pred.get("entities",[])}
            missing=sorted(gp-pp); extra=sorted(pp-gp)
            if missing or extra:
                f.write(json.dumps({"row":i,"sentence":" ".join(row["tokens"]),"gold":gold,"predicted":pred.get("entities",[]),"missed":missing,"spurious":extra,"manual_category":"REVIEW"},ensure_ascii=False)+"\n");n+=1
    print(f"Wrote {n} mistake rows to {out}. Read and manually replace REVIEW with your error category.")
if __name__=="__main__":main()
