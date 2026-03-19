# Dawson's Approach

Compression IS pattern recognition. A model that discovers "supply creates its own demand" doesn't need to memorize every economics sentence; it can predict them from the rule. The model that wins Parameter Golf isn't the one that memorizes the most training data in 16MB. It's the one that discovers the most powerful generative rules and encodes them most efficiently.

This is literally Kolmogorov complexity: the shortest program that produces the output. You're not building a lookup table. You're building a rule engine.

## How this changes the architecture

The current leaderboard treats storage and abstraction as separate problems: "how do I cram more parameters into 16MB?" (`INT6`, wider MLP) without asking what those parameters should encode. The winning axis is both simultaneously: maximize the number of parameters and make each one encode a more fundamental pattern. Compression and abstraction aren't trade-offs; they're the same thing. A cleaner rule compresses better. A better compression scheme forces cleaner rules.

Three design principles follow:

## 1. Depth recurrence = iterative reasoning AND massive parameter reuse

A 2-layer block looped 32 times gives you 64 effective layers of depth from 2 layers of storage. That's a 32x compression ratio on depth, freeing enormous budget to make those 2 layers wider and richer. But it's not just parameter sharing. It's a model that refines its understanding with each pass.

- Pass 1: syntax
- Pass 5: local semantics
- Pass 15: logical relationships
- Pass 30: high-level inference

The model learns to encode reasoning procedures in its weights, not facts. Those same 2 layers handle every input, so they must be general-purpose thinking operations.

The dual win: you fit 32x more effective depth into the same 16MB (storage), and the reuse constraint forces the weights to learn operations general enough to be useful at every depth level (abstraction). Rules generalize, facts don't, and reused parameters can only store rules.

## 2. Information bottleneck as both compressor and regularizer

BitNet's ternary weights `{-1, 0, +1}` compress to about `1.58` bits per parameter, roughly 4x more parameters than `FP16` in the same 16MB. That's about `80M` parameters where others fit about `20M`. But ternary isn't just denser storage. A weight can only say "positive relationship," "negative relationship," or "irrelevant." The model can't encode noisy continuous memorization patterns. It's forced to find the cleanest, most binary rules in the data, like forcing a physicist to express everything as simple equations.

The dual win: 4x more parameters in 16MB (storage), and each parameter is structurally forced toward maximally general binary relationships (abstraction). The compression format itself produces insight. `80M` ternary parameters, each encoding one clean relationship, iterated 32 times to build up complex reasoning from simple primitives.

## 3. Adaptive compute = allocate thinking where rules are hardest to apply

Not all text is equally patterned.

- `"The cat sat on the"` -> `"mat"` needs 2 recurrences.
- `"Given that Q3 margins compressed due to rising input costs, the most likely board response is"` needs 30 recurrences.

The model should learn to exit early on easy predictions and think longer on hard ones. Geiping et al. showed this works: their recurrent model naturally learned to use fewer loops for easy inputs. This is "derive when you need to, recall when you can." Early exit also saves training FLOPS, meaning you get more gradient steps in the 10-minute window. More steps means better-learned rules.

## The concrete strategy: The Rule Engine

### Architecture

- 2-3 shared transformer blocks (the "reasoning core")
- Ternary weights (BitNet `1.58`-bit): 4x param density + forced abstraction
- Looped `R=32` at inference, variable `R` during training
- Byte-level tokenizer (`vocab=256`): no wasted params on embeddings
- Adaptive early exit: easy tokens use fewer loops, saving FLOPS for more training steps

### Training

- Phase 1 (first 3 min): train on high-structure text (math, code, structured writing) to build the rule library
- Phase 2 (next 5 min): train on full FineWeb to apply rules to messy real-world text
- Phase 3 (final 2 min): QES fine-tuning pass in ternary space to sharpen the rules without destroying them

### Evaluation

- Sliding window at `4096` context
- `R=32` recurrences (let it think)
- Adaptive depth per token

## Why this could win

Everyone else is optimizing along one axis, either more parameters or smarter training. This approach optimizes both simultaneously: ternary weights plus recurrence give you 4x the parameters at 32x the effective depth (storage), while the ternary bottleneck plus reuse constraint forces every one of those parameters toward clean abstractions (quality). You're on a different curve of the `L(N)` frontier where `N` measures both parameter count and reasoning capacity per parameter.

## Why it might not

BitNet native training, depth recurrence, and adaptive exit is a triple-hard implementation challenge. Each alone is research-grade. Combined in 10 minutes of training time, it might not converge. The safe bet is `INT6` plus sliding window. The swing bet is this.

Train the rule engine with standard backprop, then use QES to do targeted optimization in the ternary parameter space where gradients don't reach.
