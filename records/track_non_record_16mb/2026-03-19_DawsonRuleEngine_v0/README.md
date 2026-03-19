# Dawson Rule Engine v0

This is the first concrete experiment derived from `DAWSON_APPROACH_V2.md`.

It is intentionally modest:

- shared-block recurrence instead of a full custom recurrent architecture
- lightweight per-loop specialization via LoRA adapters
- sliding-window evaluation retained from the public record script
- QAT disabled by default to keep training speed and implementation risk reasonable

## Idea

The goal is to test the `v2` thesis in the cheapest realistic way:

- reuse parameters across looped passes
- let each loop specialize a little instead of forcing identical repeated computation
- keep the rest of the system as close as possible to a known-good standalone training script

This is not the full "rule engine" vision yet. It is the first medium-risk architecture bet.

## Default Configuration

- `VOCAB_SIZE=1024`
- `NUM_LAYERS=4`
- `NUM_LOOPS=2`
- `MODEL_DIM=640`
- `NUM_HEADS=10`
- `NUM_KV_HEADS=5`
- `MLP_MULT=2`
- `LORA_RANK=8`
- `QAT=0`
- `EVAL_STRIDE=64`

Interpretation:

- 4 unique blocks are reused across 2 loops
- effective depth is 8 blocks of computation
- LoRA provides cheap per-loop specialization without discarding the storage benefit of shared blocks

## Why This First

This experiment tries to respect the challenge's real tradeoffs:

- more architectural creativity than the baseline
- much less implementation risk than ternary training or token-level adaptive exit
- still close enough to the public scripts that we can debug it quickly on a single H100

## 1xH100 Smoke Test

```bash
RUN_ID=dawson_rule_v0_smoke \
DATA_PATH=./data/datasets/fineweb10B_sp1024/ \
TOKENIZER_PATH=./data/tokenizers/fineweb_1024_bpe.model \
VOCAB_SIZE=1024 \
ITERATIONS=500 \
TRAIN_BATCH_TOKENS=131072 \
VAL_LOSS_EVERY=0 \
torchrun --standalone --nproc_per_node=1 \
  records/track_non_record_16mb/2026-03-19_DawsonRuleEngine_v0/train_gpt.py
```

## 1xH100 Full 10-Minute Run

```bash
RUN_ID=dawson_rule_v0_1xh100 \
DATA_PATH=./data/datasets/fineweb10B_sp1024/ \
TOKENIZER_PATH=./data/tokenizers/fineweb_1024_bpe.model \
VOCAB_SIZE=1024 \
MAX_WALLCLOCK_SECONDS=600 \
torchrun --standalone --nproc_per_node=1 \
  records/track_non_record_16mb/2026-03-19_DawsonRuleEngine_v0/train_gpt.py
```

## Things To Watch

- step time versus the baseline
- whether recurrence plus LoRA improves final `val_bpb` enough to justify slower throughput
- final compressed model size
- whether eval time remains reasonable on a single H100

If this loses badly on throughput or quality, the next safer revision is probably:

- `NUM_LAYERS=4`
- `NUM_LOOPS=2`
- `MODEL_DIM=576`
- `LORA_RANK=4`

If it is competitive, then the next move is to test:

- slightly wider recurrent cores
- fp16 passthrough for the most sensitive tensors
- coarse extra eval compute
