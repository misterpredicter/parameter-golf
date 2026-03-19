# Dawson's Approach V2

## The Thesis

Parameter Golf is not fundamentally a memorization contest. It is a search for the most reusable predictive structure you can fit into a tiny artifact and train under a brutal time budget.

Compression and pattern discovery are the same objective. A model that discovers a compact rule does not need to memorize every sentence implied by that rule. In that sense, the challenge really is adjacent to Kolmogorov complexity: we want the shortest program that reproduces the data well.

But the practical objective is stricter than pure compression. This challenge rewards creativity, deep problem-solving, and a willingness to make tradeoffs. So the real target is:

**Find the most powerful rules per byte, per FLOP, and per minute.**

The winning system is unlikely to be the one with the most parameters alone. It is more likely to be the one that chooses the best tradeoff between:

- artifact size
- training throughput
- post-quantization quality
- evaluation strategy
- architectural bias toward reusable rules

This is not "build the biggest lookup table that fits in 16MB." It is "build the smallest rule engine that still learns the right abstractions fast enough to matter."

## Revised Core Claim

The first version of this idea was directionally right but too absolute. Recurrence, ternary weights, byte-level tokenization, and adaptive compute are all interesting, but stacking all of them at once is too much risk for a 10-minute training challenge.

The stronger version is:

**Use compression methods that actively encourage abstraction, but only when they improve final post-quant evaluation score under the actual training and eval budgets.**

That means we should favor methods that:

- reuse parameters without destroying throughput
- compress aggressively without wrecking the most sensitive tensors
- allocate more context or compute where it measurably improves score
- keep implementation complexity low enough to iterate quickly

## Five Design Principles

## 1. Parameter reuse is good only if the compute bill stays sane

Depth recurrence is still promising, but recurrence is not free depth. It saves storage, not FLOPs.

A 2-layer core looped 32 times may be elegant in theory, but in this challenge it is probably too expensive unless the model learns dramatically better with far fewer stored weights. The better framing is modest recurrence:

- a small shared reasoning core
- a limited number of recurrent passes
- lightweight per-pass conditioning so repeated computation is not identical

The goal is not maximal loop count. The goal is better quality per stored parameter than a non-recurrent baseline.

## 2. Quantization should shape the model, not just shrink it

Low-bit weights are valuable for two reasons:

- they reduce artifact size
- they constrain the model toward cleaner, more reusable structure

But not every tensor should be treated the same. Some weights are robust under aggressive quantization; others are highly sensitive. The practical lesson is mixed precision by sensitivity:

- quantize robust matrices hard
- protect fragile tensors like embeddings or output pathways when needed
- optimize for post-quant score, not pre-quant elegance

The right question is not "can we make everything ternary?" It is "which parts benefit from being forced into simple structure, and which parts need precision to preserve the rules we learned?"

## 3. Better compression includes better evaluation

A submission is judged by final measured compression performance, not by philosophical purity. That means evaluation strategy is part of the model.

If longer context or sliding-window scoring extracts more value from the same learned rules, that is not cheating the idea. It is completing it. A rule engine is only as good as the conditions under which we let it apply its rules.

So the thesis has to explicitly include:

- long effective context when it helps
- sliding-window evaluation where allowed
- post-training export decisions as part of the design

The challenge is not just to learn good rules. It is to preserve and expose them at evaluation time.

## 4. Adaptive compute should be coarse before it is fine

The intuition behind adaptive compute is strong: easy predictions need less thought than hard ones. But per-token dynamic exit may be too complex and too inefficient for the hardware regime.

A better progression is:

- fixed compute in the main training path
- optional extra compute at eval
- coarse routing by sequence, window, or batch region before trying token-level exit

This keeps GPU utilization healthier and reduces implementation risk while preserving the core insight: not all predictions deserve equal compute.

## 5. Curriculum should build transferable rules, not just novelty

A curriculum can help, but only if it teaches abstractions that transfer to FineWeb under the actual budget.

The strongest version is not "train on random clever domains first." It is:

- start with easier or more structured slices of the target distribution
- move to broader and messier text
- finish with compression-aware fine-tuning

The model should learn reusable predictive structure, but it should learn it from data that still pays off on the benchmark.

## The Rule Engine V2

This leads to a more grounded version of the architecture.

### Architecture

- Small tokenizer, likely `512-1024` vocab, unless experiments prove byte-level is worth the extra sequence cost
- `2-4` shared transformer blocks as the reasoning core
- `4-8` recurrent applications of that core, not `32` by default
- Lightweight per-loop modulation such as loop embeddings, gates, or separate norms
- Strong attention to the embedding/output path, since it is often both parameter-heavy and quantization-sensitive

### Compression Strategy

- Aggressive low-bit export for robust tensors
- Higher precision passthrough for especially sensitive tensors when justified by score
- Compression-aware late training or brief QAT-style refinement only if the overhead is worth it
- Measure success by final compressed artifact score, not by theoretical bit efficiency alone

### Training Strategy

- Phase 1: short-context, high-throughput learning on easier or more structured slices of the target data
- Phase 2: main bulk training on the actual challenge distribution
- Phase 3: short late-stage pass focused on preserving post-quant performance

### Evaluation Strategy

- Longer effective context than training when affordable
- Sliding-window evaluation if it produces a real score gain within eval constraints
- Optional extra recurrent passes at eval only if they improve score enough to justify the time

## The Real Competitive Edge

The edge is not "use the most exotic architecture."

The edge is:

1. pick one non-obvious structural bet
2. support it with boring, disciplined systems choices
3. optimize the actual judged metric end to end

That is more aligned with the spirit of the challenge anyway. Creativity matters here, but so does judgment. The interesting submission is not the one that combines every advanced idea. It is the one that makes a few sharp bets, shows clear tradeoffs, and executes them cleanly.

## Recommended Bet Structure

To make this thesis actionable, the work should be split into three risk levels.

### Safe Bet

- longer context
- sliding-window eval
- LR and warmdown tuning
- mixed-precision export by tensor sensitivity

This is the score-chasing path.

### Medium Bet

- modest recurrence with shared blocks
- simple per-loop conditioning
- no fancy token-level adaptive exit

This is the architecture path.

### Swing Bet

- ternary or near-ternary submodules
- coarse adaptive compute
- compression-aware fine-tuning in low-bit space

This is the originality path.

## Final Position

The best version of this idea is not "compression versus abstraction." It is:

**compression through abstraction, under hard compute constraints.**

That is the actual game. Learn rules instead of facts, but only where the rules are cheap enough to learn, cheap enough to store, and visible enough at evaluation time to improve the final score.

If this thesis is right, the winning model will not just be smaller. It will be more opinionated about what deserves to be stored at all.
