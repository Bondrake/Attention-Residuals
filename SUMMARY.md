# Attention Residuals — Paper Summary

**Authors:** Kimi Team (MoonshotAI)

## Problem

Standard residual connections in LLMs (`h_l = h_{l-1} + f(h_{l-1})`) accumulate all layer outputs with fixed unit weights. With PreNorm, this causes hidden-state magnitudes to grow as O(L) with depth, progressively diluting each layer's contribution. Each layer can only access its immediate predecessor — a compressed state conflating all earlier outputs — with no mechanism for selective retrieval.

## Core Idea: Attention Residuals (AttnRes)

Drawing a formal **duality between depth-wise accumulation and sequential RNN recurrence**, the authors propose replacing fixed residual accumulation with **softmax attention over preceding layer outputs**:

- **Full AttnRes**: Each layer computes attention over all previous layer outputs using a single learned pseudo-query vector `w_l ∈ R^d` per layer. Attention weights are input-dependent (content-aware), enabling selective depth-wise retrieval.
- **Block AttnRes**: To reduce O(Ld) memory/communication to O(Nd), layers are partitioned into N blocks. Within blocks, standard residual summation is used. Across blocks, softmax attention is applied over N block-level representations. ~8 blocks recovers most of Full AttnRes's benefit.

## Key Design Choices

- **Learned pseudo-query** (not input-dependent) per layer — enables parallel computation
- **RMSNorm on keys** — prevents large-magnitude outputs from dominating attention
- **Zero initialization** — starts as uniform averaging, avoids training instability
- **Softmax > sigmoid** — competitive normalization forces sharper selection

## Infrastructure for Scale

- **Cross-stage caching** for pipeline parallelism: eliminates redundant block transmissions (V× improvement)
- **Two-phase inference**: Phase 1 batches inter-block attention for all layers in a block; Phase 2 handles sequential intra-block computation with online softmax merge. End-to-end inference overhead < 2%
- **Memory-efficient prefilling** via sequence sharding across tensor-parallel devices

## Results

- **Scaling laws**: Block AttnRes matches a baseline trained with **1.25× more compute**
- **48B model (3B activated, 1.4T tokens)**: Improves on all downstream benchmarks vs. baseline, with notable gains on GPQA-Diamond (+7.5), Math (+3.6), HumanEval (+3.1)
- **Training dynamics**: Bounded output magnitudes (vs. monotonic growth), more uniform gradient distribution across depth
- **Optimal architecture shifts deeper**: AttnRes favors deeper, narrower networks (optimum at d/L_b ≈ 45 vs. baseline's ≈ 60)

## Theoretical Contribution

A **unified structured-matrix analysis** shows that standard residuals and prior variants (Highway, mHC) correspond to **depth-wise linear attention** (with varying semiseparable rank), while AttnRes performs **depth-wise softmax attention** — completing for depth the same linear-to-softmax transition that was transformative over sequences.

## Ablation Highlights

- Input-dependent mixing outperforms static coefficients (DenseFormer shows no gain over baseline)
- Block size degrades gracefully: S=2,4,8 all near-optimal; larger blocks approach baseline
- Multi-head depth attention hurts — optimal depth mixture is uniform across channels
- Sliding-window access is much worse than block attention, showing distant layer access matters
