# KillStack v6 — Dense 10x512, 3x MLP, BigramHash, SmearGate, INT6+zstd-22

Non-record submission (8xA100, not H100). Best of 5 experimental runs on this architecture.

## Trainer Changes from Baseline

Built on the LeaderboardBlend fork of `train_gpt.py` with the following additions:

1. **BigramHash embedding** — 4096-bucket bigram hash with dim=128, projected to model_dim=512. Adds co-occurrence signal before RMS normalization. Zero-initialized (starts as no-op, learns from gradient). ~590K params.

2. **SmearGate** — Per-dimension learned blend of current and previous token hidden states. Applied after RMS norm, before transformer blocks. Zero-initialized (starts at 50/50 blend). 512 params.

3. **3x MLP** — `MLP_MULT=3` (hidden=1536) instead of default 2x. Uses the compression headroom freed by INT6+zstd-22.

4. **INT6 entropy reduction** — Middle transformer layers (skip first 2 and last 2) have INT8 quantized weights rounded to nearest multiple of 4, reducing entropy for better compression. Weights still stored as INT8.

5. **zstd-22 compression** — Replaces zlib-9 for the final artifact. Combined with INT6, achieves ~18% smaller artifacts than INT8+zlib.

6. **LAWA infrastructure** — Present in code but disabled (`LAWA=0`). Testing showed LAWA averaging during warmdown hurts final BPB.

## Model Config

```
Dense 10-layer transformer, width 512
- 8 attention heads, 4 KV heads (GQA)
- 3x MLP (hidden=1536, relu^2)
- Tied embeddings with overtone init + phase-scheduled resid_mix
- BigramHash (4096 buckets, bigram_dim=128)
- SmearGate (512 learnable gate params)
- Skip connections (U-Net style encoder/decoder split)
- FP16 tied embedding export
- Total params: 24,730,705
```

## Reproduction Command

```bash
RUN_ID=dawson_killstack_v6_a100 \
DATA_PATH=./data/datasets/fineweb10B_sp1024/ \
TOKENIZER_PATH=./data/tokenizers/fineweb_1024_bpe.model \
VOCAB_SIZE=1024 \
NUM_LAYERS=10 \
MLP_MULT=3 \
MUON_WEIGHT_DECAY=0.02 \
WARMDOWN_ITERS=1800 \
MAX_WALLCLOCK_SECONDS=600 \
INT6_NUM_LAYERS=10 \
INT6_SKIP_FIRST=2 \
INT6_SKIP_LAST=2 \
USE_ZSTD22=1 \
LAWA=0 \
BIGRAM_VOCAB_SIZE=4096 \
BIGRAM_DIM=128 \
python -m torch.distributed.run --standalone --nproc_per_node=8 \
  train_gpt.py
```

Requires `pip install zstandard`.

## Key Metrics

- Pre-quant eval at stop: `val_loss:2.0446`, `val_bpb:1.2109`
- Post-quant roundtrip eval: `val_loss:1.9996`, `val_bpb:1.1843`
- Exact: `final_int8_zlib_roundtrip_exact val_loss:1.99958608 val_bpb:1.18426902`
- Steps: 5655/20000 (wallclock capped at 600s)
- Step avg: 106.12ms
- Peak memory: 12638 MiB allocated, 12798 MiB reserved
- Serialized model int8+zstd-22: 15,517,187 bytes
- Code size: 65,534 bytes
- Total submission size: 15,582,721 bytes

## Training Volume

- Global batch: 524,288 tokens/step
- Total train tokens seen: ~2.96B (5655 steps x 524,288)
- Hardware: 8x NVIDIA A100-SXM4-80GB (Akash Network)

## Experimental Runs (same architecture, different configs)

| Run | BPB | Notes |
|-----|-----|-------|
| **v6 (this)** | **1.1843** | 3x MLP, no LAWA |
| v5 | 1.2251 | With LAWA — regression (averaging during warmdown hurts) |
| v7 | 1.1819 | OrthoInit — best BPB but artifact 16.37MB (over limit) |
| v8 | 1.1856 | Longer warmdown (2400) + higher LR (0.05) — no improvement |
| v9 | 1.1874 | Late QAT at 75% — slows training, no benefit |

## Included Files

- `train_gpt.py` — code snapshot used for the run
- `train.log` — training log from the A100 run
- `submission.json` — leaderboard metadata
- `README.md` — this file
