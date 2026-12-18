# Data-size ablation

The ablation changes training subset size from 12,000 to 3,000 rows. Model, deterministic prepared data, validation set (1,000 rows), seed (42), epochs (1), optimizer/training hyperparameters, checkpoint selection by validation loss, and test scoring protocol are held fixed. The 3,000 rows are the first 3,000 rows from the deterministically shuffled prepared training file.

## Results

| Type | 3,000-row F1 | 12,000-row F1 |
|---|---:|---:|
| PER | 0.2463 | 0.4010 |
| ORG | 0.1961 | 0.2883 |
| LOC | 0.3225 | 0.4416 |
| Overall | 0.2530 | 0.3789 |

The 3,000-row model's overall 95% bootstrap interval is 0.2329–0.2768; the 12,000-row model's is 0.3547–0.4052. Invalid JSON shares are 6.46% and 5.54%, respectively. Both intervals use 1,000 test-row bootstrap resamples with seed 42. The larger subset performed better in this run; this is one seed and should not be generalized beyond the experiment.

## Run details

- Model: `Qwen/Qwen2.5-0.5B-Instruct`
- LoRA: rank 8, alpha 16, dropout 0.05; q/k/v/o projections
- Sequence length 256; one epoch; learning rate 1e-4
- Seed 42; best checkpoint selected by validation loss
- Training runtime: 7,181 seconds (~2 hours)
- Final train loss: 0.1921; validation loss: 0.1510
- Test inference time: 2,519 seconds

See `ablation-config.json`, `outputs/ablation/metrics.json`, and `outputs/ablation_adapter/checkpoint-188/trainer_state.json` for the configuration and detailed logs.
