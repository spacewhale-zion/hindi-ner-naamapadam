"""Disaggregate exact row removals in the preparation pipeline for the raw Hindi Naamapadam zip."""
import argparse, hashlib, json, zipfile
from collections import Counter
from pathlib import Path

def rows(z, name):
    for line in z.open(name):
        yield json.loads(line)

def key(row):
    toks=row.get("tokens",row.get("words",[]))
    return hashlib.sha256(" ".join(toks).encode("utf-8")).hexdigest()

def main():
    p=argparse.ArgumentParser();p.add_argument("dataset_zip");p.add_argument("--output",default="overlap_removal_audit.json");a=p.parse_args()
    z=zipfile.ZipFile(a.dataset_zip)
    test_keys={key(r) for r in rows(z,"hi_test.json")}
    counts=Counter(); val_keys=set(); val_seen=set()
    for r in rows(z,"hi_val.json"):
        k=key(r)
        if k in test_keys: counts["validation_test_overlap_rows"]+=1
        elif k in val_seen: counts["validation_duplicate_rows"]+=1
        else: val_seen.add(k);val_keys.add(k)
    train_seen=set()
    for r in rows(z,"hi_train.json"):
        k=key(r)
        if k in test_keys: counts["train_test_overlap_rows"]+=1
        elif k in train_seen: counts["train_duplicate_rows_after_test_filter"]+=1
        elif k in val_keys: counts["train_validation_overlap_rows"]+=1
        else: train_seen.add(k)
    counts["train_rows_removed_total"]=counts["train_test_overlap_rows"]+counts["train_duplicate_rows_after_test_filter"]+counts["train_validation_overlap_rows"]
    result={"method":"same precedence as prepare_data.py: remove test overlaps first, then within-split duplicates, then train rows overlapping decontaminated validation; exact SHA256 of space-joined source tokens","removal_rows":dict(counts)}
    Path(a.output).write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding="utf-8");print(json.dumps(result,ensure_ascii=False,indent=2))
if __name__=="__main__":main()
