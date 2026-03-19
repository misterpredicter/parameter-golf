# Dawson Rule Engine v2

This is the first recurrent configuration that looked competitive in single-H100 smoke tests.

It keeps the same shared-block recurrence idea as `v0` and `v1`, but removes the per-loop LoRA adapters and uses gentler learning rates. In practice, that was the first version that avoided optimization blowups while still matching or slightly beating the public baseline's smoke-test learning curve.

## Default Configuration

- `VOCAB_SIZE=1024`
- `NUM_LAYERS=4`
- `NUM_LOOPS=2`
- `MODEL_DIM=768`
- `NUM_HEADS=12`
- `NUM_KV_HEADS=6`
- `MLP_MULT=2`
- `LORA_RANK=0`
- `QAT=0`
- `MATRIX_LR=0.03`
- `SCALAR_LR=0.03`
- `EVAL_STRIDE=64`

Interpretation:

- 4 unique blocks are reused twice for an effective depth of 8
- no per-loop adapters; the shared core must do the real work
- training is slightly more conservative than the baseline in order to stabilize recurrence

## Why This Version Matters

`v0` was fast but underpowered. `v1` added capacity but trained poorly. `v2` was the first version where the recurrent idea itself looked viable:

- stable training
- strong throughput
- smoke-test train loss slightly better than the baseline at matched checkpoints
- smoke-test pre-quant `val_bpb` slightly better than the baseline

That does not prove the model will win under full 8xH100 conditions, but it does show the idea deserves a real longer run.

## 1xH100 Smoke Test

```bash
RUN_ID=dawson_rule_v2_smoke \
DATA_PATH=./data/datasets/fineweb10B_sp1024/ \
TOKENIZER_PATH=./data/tokenizers/fineweb_1024_bpe.model \
VOCAB_SIZE=1024 \
ITERATIONS=500 \
TRAIN_BATCH_TOKENS=131072 \
VAL_LOSS_EVERY=0 \
torchrun --standalone --nproc_per_node=1 \
  records/track_non_record_16mb/2026-03-19_DawsonRuleEngine_v2/train_gpt.py
```

## 1xH100 Full 10-Minute Run

```bash
RUN_ID=dawson_rule_v2_1xh100_10min \
DATA_PATH=./data/datasets/fineweb10B_sp1024/ \
TOKENIZER_PATH=./data/tokenizers/fineweb_1024_bpe.model \
VOCAB_SIZE=1024 \
MAX_WALLCLOCK_SECONDS=600 \
torchrun --standalone --nproc_per_node=1 \
  records/track_non_record_16mb/2026-03-19_DawsonRuleEngine_v2/train_gpt.py
```

## 8xH100 Trial Command

```bash
RUN_ID=dawson_rule_v2_8xh100 \
DATA_PATH=./data/datasets/fineweb10B_sp1024/ \
TOKENIZER_PATH=./data/tokenizers/fineweb_1024_bpe.model \
VOCAB_SIZE=1024 \
MAX_WALLCLOCK_SECONDS=600 \
torchrun --standalone --nproc_per_node=8 \
  records/track_non_record_16mb/2026-03-19_DawsonRuleEngine_v2/train_gpt.py
```

## What To Watch

- final `val_bpb` before quantization
- post-quant roundtrip `val_bpb`
- actual steps reached in 10 minutes
- whether sliding-window eval remains worth its cost under the larger run
