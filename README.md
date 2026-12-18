# Hindi Named Entity Extraction (Naamapadam)

LoRA fine-tuning of `Qwen/Qwen2.5-0.5B-Instruct` to emit JSON entities (`PER`, `ORG`, `LOC`) for Hindi sentences. Full experimental methods, metrics, data audit, error review, limitations, and reproduction notes are in [REPORT.md](REPORT.md).

## Test results

| System | Train rows | Overall F1 | 95% bootstrap CI | Invalid JSON |
|---|---:|---:|---:|---:|
| Base prompted model | 0 | 0.062 | 0.050–0.075 | 0.00% |
| LoRA full run | 12,000 | 0.379 | 0.355–0.405 | 5.54% |
| LoRA data-size ablation | 3,000 | 0.253 | 0.233–0.277 | 6.46% |

The full run's 867-row test-set bootstrap interval is separated from the baseline interval. Each training configuration used one seed; see the report for limits on interpretation.

## Contents

- `scripts/`: audit, data preparation, training, evaluation, scoring saved predictions, error review, tokenizer cost.
- `configs/` and `ablation-config.json`: reproducible main and ablation settings.
- `data/processed/`: 12,000 prepared training examples, 1,000 validation examples, and preparation counts; no test examples.
- `outputs/`: adapters, predictions, metrics, audits, and review queue.
- `dataset_card.md`, `model_card.md`: publication cards for Hugging Face.

## Reproduce

Run the Kaggle notebook in `kaggle/` with Internet and a GPU enabled. The recorded environment was Python 3.13.16, PyTorch 2.11.0+cu130, Transformers 5.20.2, Datasets 3.6.0, PEFT 0.21.2, and Accelerate 1.15.0. Use the exact dataset-library pin and PEFT compatibility note in the notebook instructions. After restoring dependencies, run the audit/preparation, baseline evaluation, training, and final evaluation in order. Never select checkpoints on test results.

## Remaining submission details

- Resume: [Aryan Raj](https://drive.google.com/file/d/1z4z3okYuc9k3TEnuiGuAacLVjPhozGca/view)
- GitHub: [spacewhale-zion/hindi-ner-naamapadam](https://github.com/spacewhale-zion/hindi-ner-naamapadam)
- Hugging Face model adapter: [SpaceWhaleZion/qwen2.5-0.5b-hindi-ner-naamapadam](https://huggingface.co/SpaceWhaleZion/qwen2.5-0.5b-hindi-ner-naamapadam)
- Hugging Face processed dataset: [SpaceWhaleZion/naamapadam-hi-ner-12k-processed](https://huggingface.co/datasets/SpaceWhaleZion/naamapadam-hi-ner-12k-processed)

The training-label noise examples are candidate projection errors, not adjudicated error rates. The 30-row test error sample was manually verified by the researcher after AI-assisted initial categorization; AI assistance is disclosed in the report.

The adapter metadata does not pin a base-model commit, and the Kaggle saved-version identifier was not retained; see the report's reproducibility limitations.
