---
license: cc0-1.0
language:
  - hi
task_categories:
  - token-classification
  - text-generation
pretty_name: Naamapadam Hindi NER (processed 12k subset)
size_categories:
  - 10K<n<100K
---

# Processed Naamapadam Hindi NER subset

Built from [`ai4bharat/naamapadam`, config `hi`](https://huggingface.co/datasets/ai4bharat/naamapadam), CC0-1.0. The source contains machine-projected train/validation labels and a manually labeled test split. This repository publishes only processed training and validation examples; no test examples or labels are included.

Fine-tuned adapter and results: [Qwen2.5 Hindi NER model](https://huggingface.co/SpaceWhaleZion/qwen2.5-0.5b-hindi-ner-naamapadam). Code and report: [GitHub repository](https://github.com/spacewhale-zion/hindi-ner-naamapadam).

## Files and fields

- `train.jsonl`: 12,000 rows.
- `validation.jsonl`: 1,000 rows.
- Each JSONL row has `sentence` (Hindi tokens joined with one space) and `entities`, a list of `{ "text": ..., "type": ... }` with `type` in PER, ORG, LOC.
- `preparation_report.json`: source split sizes and row-removal counts.

## Preparation

1. Loaded the Hindi config and joined source tokens with one space.
2. Hashed joined sentence strings for exact duplicate and cross-split overlap checks.
3. Removed train rows overlapping test (20), then duplicate train rows (22,482), then train rows overlapping the decontaminated validation set (670); also removed validation/test overlap rows (357) and duplicate validation rows (5). The 22,482 and 670 train counts are disjoint sequential rules.
4. Reserved validation before selecting train; shuffled eligible rows deterministically with seed 42; selected 12,000 train and 1,000 validation rows.
5. Converted BIO tags to entity spans and JSON entities.

The test split was read only for sentence-level decontamination; test labels were not used to create these files. Counts for cross-split unique sentence intersections and row-level removals differ because duplicates can create multiple row occurrences.

## Limitations

The source labels were machine projected. No heuristic corrections or filtering were applied. An exploratory review found candidate false-positive and span/type projection patterns, but they were not used to alter this dataset because the train split has no human gold labels. See `label_noise_candidates.csv` in the code repository. The selected 12,000 rows are a reproducible subset, not the full source train split.

## Citation

Mhaske et al. (2022), [Naamapadam: A Large-Scale Named Entity Annotated Data for Indic Languages](https://arxiv.org/abs/2212.10168). See the original dataset card for licensing and source details.
