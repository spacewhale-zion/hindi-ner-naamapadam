# Hindi Named Entity Extraction: Data, Fine-Tuning, and Evaluation

**Status:** Results from the Kaggle runs. The base-model revision and saved Kaggle notebook version were not captured; these reproducibility limits are stated below.

## Summary

I fine-tuned `Qwen/Qwen2.5-0.5B-Instruct` with LoRA to extract PER, ORG, and LOC entities from Hindi sentences as JSON. On the 867-row hand-labeled test split, the 12,000-row run reached overall exact-match F1 **0.379** (95% bootstrap interval **0.355–0.405**), compared with **0.062** for the prompted base model (interval **0.050–0.075**). A controlled 3,000-row data-size ablation scored **0.253** (interval **0.233–0.277**). The test intervals for the base, ablation, and full run are separated. Fine-tuning improved all three entity classes in these runs, while invalid JSON rose from 0% at baseline to 5.54% for the full run and 6.46% for the ablation.

These results come from one training seed per setting. Bootstrap intervals quantify test-row uncertainty; they do not replace multiple training seeds. The data preparation removes duplicates and cross-split overlap but does **not** apply a label-noise filter. An exploratory review of candidate errors in the selected training sample is documented below; without human gold labels for train, these are plausible projection-noise cases rather than adjudicated error rates.

## Reproducibility and compute

- Dataset: `ai4bharat/naamapadam`, Hindi config `hi`.
- Model: `Qwen/Qwen2.5-0.5B-Instruct`, 0.5B parameters, Apache-2.0.
- Compute: Kaggle Notebook, Tesla T4 x2 accelerator option; training logs reported a Tesla T4 with 14.56 GiB visible VRAM. Training was FP16.
- Environment reported by the Kaggle session: Python 3.13.16; PyTorch 2.11.0+cu130; Transformers 5.20.2; Datasets 3.6.0; PEFT 0.21.2; Accelerate 1.15.0.
- Seed: 42 for both runs; one epoch each.
- Full run: 12,000 train examples, 1,000 validation examples; 750 optimizer steps; training runtime 30,892.4 seconds (8 h 34 min 52 sec); train loss 0.1309; validation loss 0.11235.
- 3,000-row ablation: 3,000 train examples, same 1,000-row validation set; 188 steps; training runtime 7,181.1 seconds (1 h 59 min 41 sec); train loss 0.1921; best validation loss 0.15085 (the final logged evaluation was 0.15100).
- LoRA: targets `q_proj`, `k_proj`, `v_proj`, and `o_proj`; rank 8; alpha 16; dropout 0.05.
- Sequence length 256; learning rate 1e-4; per-device batch size 1; gradient accumulation 8; gradient checkpointing; AdamW (`adamw_torch`). Checkpoint selection used validation loss, never test score.
- The adapter metadata has `revision: null`; the base model was loaded by model ID without pinning a Hub commit. The exact source revision used during training cannot be recovered from the saved artifacts. The Kaggle notebook source is included in this repository, but its Kaggle saved-version identifier was not captured.

## Dataset audit and preparation

The dataset card describes machine-projected training and validation labels and a manually labeled test set. The observed dataset had 985,787 train, 13,460 validation, and 867 test rows. The extracted schema was `tokens` plus `ner_tags`; tags were the seven BIO classes `O`, `B/I-PER`, `B/I-ORG`, and `B/I-LOC`.

The current dataset card's Hindi split table reports 437 test examples and its example/fields use `words` and `ner`; the downloaded dataset instead yielded 867 test rows and `tokens`/`ner_tags`. The assessment PDF also states 867. This mismatch should be reported as a dataset-card discrepancy, with the observed schema and counts used for the experiment. [Naamapadam dataset card](https://huggingface.co/datasets/ai4bharat/naamapadam)

The audit found 22,613 excess duplicate train rows, 5 excess duplicate validation rows, and 3 excess duplicate test rows. Unique exact-sentence overlaps were train/test 16, train/validation 559, and validation/test 357. Preparation removed these disjoint row counts in order: 20 train rows overlapping test; 22,482 duplicate train rows after test filtering; 670 train rows overlapping the decontaminated validation set; 357 validation rows overlapping test; and 5 duplicate validation rows. Thus the combined non-test train removal is 23,152 rows and the total train removal is 23,172. Counts are sequential row removals, whereas the audit cross-split figure is a count of unique sentence strings.

The prepared run used a deterministic seed-42 shuffle, reserved validation first, selected the first 12,000 eligible train rows and 1,000 validation rows, and never exported test rows to training files. The ablation used the first 3,000 rows of the same shuffled prepared training file. The test sentences were read only to decontaminate train/validation; test labels were not used for fitting or checkpoint selection.

### Exploratory training-label noise review

I screened the converted machine-labeled targets from the selected 12,000-row training sample for repeated suspicious spans and inspected their sentence context. This identified recurring candidate patterns: adjectival demonyms labeled as locations (`अमेरिकी`/LOC, 33 occurrences); generic plural nouns labeled as locations (`राज्यों`/LOC, 45); incomplete organization spans (`सरकार`/ORG, 15, including a sentence naming `भारत सरकार`); generic or incomplete `मंत्रालय`/ORG mentions (40); and the final token `प्रदेश` labeled ORG inside names such as `मध्य प्रदेश` (12). Representative cases and caveats are in `label_noise_candidates.csv`.

These counts are occurrences in the sampled 12,000 rows, not confirmed error counts. Demonyms and generic government/ministry mentions can be annotation-policy dependent. The clearly questionable cases suggest projection can create false positives, truncate multiword entities, or misclassify part of a place name. No correction/filter was applied because there is no train gold set to adjudicate these cases; preserving the raw labels and documenting candidates was preferable to silently changing labels. Do not interpret these candidate counts as a measured dataset-wide noise rate.

## Model and output format

The model was selected to fit the under-2B parameter limit and Kaggle's available VRAM. The Qwen2.5 model card describes a 0.5B family member and multilingual support; the model card lists Apache-2.0. The instruction-tuned model was used with a prompt requiring JSON containing an `entities` list. [Model card](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct)

Using the Qwen base model's `tokenizer.json` from its Hugging Face repository and all 867 original Hindi test sentences (dataset tokens joined with spaces), sentence-only token length averaged **102.36 tokens** (median 93; range 0-448). The source dataset averages 22.94 whitespace tokens per sentence, so the tokenizer uses **4.46 subword tokens per source token** overall. This indicates notable fragmentation of Hindi words and a real context/compute cost; tokenizer efficiency was not compared against another model. Prompt plus sentence averaged **136.84 tokens**, matching the inference log. The script `scripts/tokenizer_cost.py` reproduces this measurement when passed that tokenizer JSON and the downloaded Hindi dataset archive. The adapter directory also contains a tokenizer JSON, but its lower-level tokenizer-library count differs slightly; the reported measurement uses the base tokenizer file whose prompt-inclusive count matches the evaluator.

## Test results

Entity matching is exact entity-string match after whitespace normalization. Duplicate entities are counted as multisets. A malformed output is counted as invalid and contributes no predicted entities. Each evaluation used all 867 test rows and 1,000 bootstrap resamples with seed 42.

| System | PER P/R/F1 (95% F1 CI) | ORG P/R/F1 (95% F1 CI) | LOC P/R/F1 (95% F1 CI) | Overall P/R/F1 (95% F1 CI) | Invalid JSON |
|---|---:|---:|---:|---:|---:|---:|
| Base prompted model | 0.048 / 0.034 / 0.040 (0.026–0.057) | 0.054 / 0.063 / 0.058 (0.040–0.078) | 0.104 / 0.083 / 0.092 (0.064–0.123) | 0.067 / 0.058 / 0.062 (0.050–0.075) | 0.00% |
| LoRA, 12,000 train rows | 0.547 / 0.316 / 0.401 (0.359–0.449) | 0.252 / 0.337 / 0.288 (0.250–0.327) | 0.409 / 0.480 / 0.442 (0.399–0.483) | 0.384 / 0.374 / 0.379 (0.355–0.405) | 5.54% |
| LoRA, 3,000 train rows (ablation) | 0.359 / 0.187 / 0.246 (0.211–0.291) | 0.153 / 0.274 / 0.196 (0.167–0.229) | 0.301 / 0.347 / 0.322 (0.284–0.364) | 0.245 / 0.262 / 0.253 (0.233–0.277) | 6.46% |

The full run's overall F1 was 0.317 higher than the base prompted model and 0.126 higher than the 3,000-row ablation. The non-overlapping marginal bootstrap intervals support a clear difference on this test set, but paired bootstrap intervals for the score differences were not computed. Report the one-seed limitation.

## Data-size ablation

Only training subset size changed: 12,000 versus 3,000 examples. The model, seed, data ordering, validation set, epoch count, LoRA and optimizer settings, checkpoint-selection rule, test rows, and scorer were held fixed. The larger subset scored higher overall and for PER, ORG, and LOC. This supports using more of the prepared data in this setup, while leaving open whether further data or noise filtering would help.

## Error analysis

The fine-tuned model had 723 test rows with at least one entity-level error. An AI-assisted first-pass review categorized a reproducible 30-row sample; the researcher manually verified the sample. Categories: span/boundary errors 13, type confusions 8, missed entities 4, and spurious entities 5. Example patterns include names split into pieces, contextual words absorbed into entity spans, people mislabeled as locations/organizations, omitted entities, and ordinary words incorrectly emitted as entities.

The verified row-level review is in `manual_error_review_30.csv`. AI assistance drafted the initial categories; the researcher checked them. Proposed fixes by category: span/boundary errors could be addressed with span-aware examples and stricter copy-from-sentence constraints; type confusions with contrastive examples for PER/ORG/LOC in context; missed entities with more coverage of rare names and a higher-recall training objective; spurious entities with hard negative examples and confidence thresholds; malformed JSON with constrained decoding or schema validation. These are hypotheses, not tested interventions.

## Cost, failures, and limitations

- Full model inference over 867 test sentences: 2,339 seconds (~39 min); ablation inference: 2,519 seconds (~42 min).
- Sentence-only tokenizer length: 102.36 mean subword tokens per test sentence and 4.46 subwords per source dataset token; prompt-inclusive length: 136.84 tokens.
- The baseline generated 0% invalid JSON; the full and ablation models generated 5.54% and 6.46% invalid outputs.
- Training took about 8 h 35 min for the full run and 2 h for the ablation. No peak-memory number was saved.
- Kaggle's environment required pinning `datasets==3.6.0` to load the dataset's legacy script and uninstalling an incompatible bundled `torchao` version for PEFT LoRA. These compatibility fixes and failures should be retained in the reproduction notes.
- The first ablation artifacts were lost when the Kaggle working session reset; the ablation was rerun and archived. Persist outputs before ending future sessions.
- One seed per configuration; only one subset-size ablation; no heuristic label-noise cleanup; no paired bootstrap difference interval. Training-label noise examples are candidates, not human-adjudicated counts.

## What I would do next

With one more week, inspect a stratified sample of noisy training labels, build and compare a justified filtered dataset, run multiple seeds, compute paired bootstrap intervals, improve strict JSON reliability, and compare against an encoder token-classification baseline. With a larger GPU, test a stronger multilingual model and larger controlled data/model sweeps.

## Resources and attribution

- Dataset and task: [AI4Bharat Naamapadam](https://huggingface.co/datasets/ai4bharat/naamapadam); Mhaske et al., [Naamapadam paper](https://arxiv.org/abs/2212.10168).
- Model: [Qwen2.5-0.5B-Instruct model card](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct).
- Fine-tuning/evaluation libraries: [Transformers](https://huggingface.co/docs/transformers), [Datasets](https://huggingface.co/docs/datasets), [PEFT](https://huggingface.co/docs/peft), and [Accelerate](https://huggingface.co/docs/accelerate); run versions are listed above.
- AI coding assistant: ChatGPT assisted with scaffolding/debugging and drafted the initial 30-row error categories; the researcher manually verified the sample. This assistance is disclosed here.
- Resume: [Aryan Raj](https://drive.google.com/file/d/1z4z3okYuc9k3TEnuiGuAacLVjPhozGca/view)
- Public GitHub repository: [spacewhale-zion/hindi-ner-naamapadam](https://github.com/spacewhale-zion/hindi-ner-naamapadam)
- Hugging Face model repository: [SpaceWhaleZion/qwen2.5-0.5b-hindi-ner-naamapadam](https://huggingface.co/SpaceWhaleZion/qwen2.5-0.5b-hindi-ner-naamapadam)
- Hugging Face processed dataset repository: [SpaceWhaleZion/naamapadam-hi-ner-12k-processed](https://huggingface.co/datasets/SpaceWhaleZion/naamapadam-hi-ner-12k-processed)

## Reproduction checklist

From the repository root in the Kaggle notebook environment, install the pinned requirements and compatibility fix described in `kaggle/README.md`, then run the notebook cells in order. The notebook performs the audit, deterministic data preparation, baseline evaluation, training with validation-loss checkpoint selection, final prediction generation, and review-file generation. To regenerate and score predictions from the published full adapter after restoring the prepared data files, run:

```bash
python scripts/evaluate.py --adapter outputs/adapter --output outputs/predictions.jsonl
python scripts/score_saved_predictions.py --predictions outputs/predictions.jsonl --output outputs/rescored_metrics.json
```

The first command loads the official Hindi test split, generates one JSON line per row in test order, and writes its metrics; the second independently scores that saved file. For the 3,000-row ablation, use `ablation-config.json` for training and `outputs/ablation_adapter` for evaluation. The configs, saved adapters, predictions, metrics, preparation files, and data/model cards are included with this repository.

The base-model Hub revision used for training and the Kaggle saved-version identifier were not retained, so an exact bit-for-bit rerun cannot be guaranteed. See the reproducibility limitations above.

**Before submission:** ensure the report's commands match the published code and artifacts, then submit the three public repository links and resume link through the assessment form.
