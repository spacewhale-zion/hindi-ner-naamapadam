---
license: apache-2.0
base_model: Qwen/Qwen2.5-0.5B-Instruct
library_name: peft
pipeline_tag: text-generation
language:
  - hi
tags:
  - lora
  - named-entity-recognition
  - hindi
---

# Qwen2.5-0.5B-Instruct LoRA for Hindi NER

This is a LoRA adapter for [`Qwen/Qwen2.5-0.5B-Instruct`](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct), trained on a 12,000-row processed subset of Hindi Naamapadam. It produces JSON with PER, ORG, and LOC entities. Load the adapter with the base model using PEFT; this repository is not a merged full model.

- Processed dataset: [Naamapadam Hindi 12k](https://huggingface.co/datasets/SpaceWhaleZion/naamapadam-hi-ner-12k-processed)
- Code and full report: [GitHub repository](https://github.com/spacewhale-zion/hindi-ner-naamapadam)

## Evaluation

On the 867-row Naamapadam Hindi test split, exact entity-string F1 after whitespace normalization was 0.379 overall (95% bootstrap interval 0.355–0.405), with PER 0.401, ORG 0.288, and LOC 0.442. Invalid JSON share was 5.54%. The base prompted model scored 0.062 overall; the 3,000-row data-size ablation scored 0.253. Each training setting used one seed. Full methods and limitations are in the code repository's `REPORT.md`.

## Training

FP16 LoRA, rank 8, alpha 16, dropout 0.05, targeting q/k/v/o projections; sequence length 256, one epoch, seed 42. The best checkpoint was selected by validation loss. No test labels were used in training or checkpoint selection.

## Intended use and limits

Research use for Hindi NER experiments. Outputs can be invalid JSON or contain missed, spurious, mistyped, and partial-span entities. Training labels are machine projected and no heuristic label-noise correction was applied. See the report before relying on outputs.

## License and attribution

Adapter license follows the Apache-2.0 base model; training data subset derives from CC0 Naamapadam. Cite the base model card, original dataset, and Naamapadam paper. The assessment report records AI coding assistant use and error-review assistance.
