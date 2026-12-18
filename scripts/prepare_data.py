"""Download Naamapadam Hindi and create JSON instruction examples (train/validation only)."""
import argparse
import json
import hashlib
from pathlib import Path

from datasets import load_dataset


def row_to_entities(row):
    tokens, tags = row["tokens"], row["ner_tags"]
    entities, active, kind = [], [], None
    for token, tag in zip(tokens, tags):
        # Naamapadam uses BIO IDs: O=0, B-PER/I-PER=1/2, B-ORG/I-ORG=3/4, B-LOC/I-LOC=5/6.
        names = {1: ("B", "PER"), 2: ("I", "PER"), 3: ("B", "ORG"), 4: ("I", "ORG"), 5: ("B", "LOC"), 6: ("I", "LOC")}
        prefix, typ = names.get(int(tag), ("O", None))
        if prefix != "I" or typ != kind:
            if active:
                entities.append({"text": " ".join(active), "type": kind})
                active = []
            kind = None
        if prefix in ("B", "I"):
            kind = typ
            active.append(token)
    if active:
        entities.append({"text": " ".join(active), "type": kind})
    return entities


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--output-dir", default="data/processed")
    p.add_argument("--train-limit", type=int, default=12000)
    args = p.parse_args()
    out = Path(args.output_dir); out.mkdir(parents=True, exist_ok=True)
    ds = load_dataset("ai4bharat/naamapadam", "hi", trust_remote_code=True)
    print("Observed splits:", {s: len(ds[s]) for s in ds})
    # Test sentences are consulted only to remove contamination; their labels are never read.
    sentence_key = lambda row: hashlib.sha256(" ".join(row["tokens"]).encode("utf-8")).hexdigest()
    test_keys = {sentence_key(row) for row in ds["test"]}
    val_keys, seen_train = set(), set()
    removals = {"train_test_overlap": 0, "train_duplicate_or_val_overlap": 0, "validation_test_overlap": 0, "validation_duplicates": 0}
    records = {}
    for split in ("validation", "train"):
        eligible = []
        seen = set()
        for row in ds[split]:
            key = sentence_key(row)
            if key in test_keys:
                removals["validation_test_overlap" if split == "validation" else "train_test_overlap"] += 1
                continue
            if key in seen:
                removals["validation_duplicates" if split == "validation" else "train_duplicate_or_val_overlap"] += 1
                continue
            if split == "train" and key in val_keys:
                removals["train_duplicate_or_val_overlap"] += 1
                continue
            seen.add(key)
            eligible.append((key, row))
        if split == "validation": val_keys = seen
        else: seen_train = seen
        records[split] = eligible
    # Stable shuffle avoids favoring the source dataset's ordering while remaining reproducible.
    import random
    rng = random.Random(42)
    for split, limit in (("train", args.train_limit), ("validation", 1000)):
        eligible = records[split]
        rng.shuffle(eligible)
        selected = eligible[:limit]
        path = out / f"{split}.jsonl"
        with path.open("w", encoding="utf-8") as f:
            for _, row in selected:
                record = {"sentence": " ".join(row["tokens"]), "entities": row_to_entities(row)}
                f.write(json.dumps(record, ensure_ascii=False) + "\n")
        print(f"Wrote {len(selected)} of {len(eligible)} eligible rows to {path}")
    (out / "preparation_report.json").write_text(json.dumps({"source_rows": {s: len(ds[s]) for s in ds}, "selected_rows": {s: len(records[s][: (args.train_limit if s == 'train' else 1000)]) for s in records}, "removed_rows": removals, "method": "sentence SHA256 exact match after token-space joining; deterministic shuffle seed 42; validation reserved before train; test labels never read"}, indent=2), encoding="utf-8")
    print("Removed rows:", removals)
    print("Test split deliberately not exported.")


if __name__ == "__main__": main()
